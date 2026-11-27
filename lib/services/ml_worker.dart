import 'dart:async';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;
import 'package:tflite_flutter/tflite_flutter.dart';

import '../core/bmp.dart';
import '../core/face_index.dart';
import '../core/yuv_sampler.dart';

/// One unit of work for a background isolate.
class MlRequest {
  MlRequest({
    required this.id,
    required this.nv21,
    required this.width,
    required this.height,
    required this.rowStride,
    required this.rotation,
    required this.boxCrop,
    this.faceCrop,
    required this.embed,
    required this.spoof,
    required this.thumb,
  });

  final int id;
  final TransferableTypedData nv21;
  final int width, height, rowStride, rotation;

  /// Square crop around the detection box (anti-spoof model, thumbnail).
  final CropSpec boxCrop;

  /// 5-point aligned crop for MobileFaceNet (required when [embed]).
  final CropSpec? faceCrop;
  final bool embed, spoof, thumb;
}

class MlResult {
  MlResult({
    required this.id,
    this.embedding,
    this.spoofScore,
    this.laplacian,
    this.thumbBmp,
    this.embedMs = 0,
    this.spoofMs = 0,
    this.error,
  });

  final int id;
  final Float32List? embedding;
  final double? spoofScore;
  final int? laplacian;
  final Uint8List? thumbBmp;
  final int embedMs, spoofMs;
  final String? error;
}

class _InitMsg {
  _InitMsg(this.port, this.faceNet, this.antiSpoof, this.tryGpu);
  final SendPort port;
  final Uint8List? faceNet;
  final Uint8List? antiSpoof;
  final bool tryGpu;
}

class _Ready {
  _Ready(this.port, this.accelerator);
  final SendPort port;
  final String accelerator;
}

/// A long-lived background isolate owning one or both TFLite models, so that
/// cropping, preprocessing and inference never block the UI thread.
///
/// The app runs two of these (one per model) so face embedding and the
/// anti-spoof check execute in parallel.
class MlWorker {
  MlWorker({required this.loadFaceNet, required this.loadAntiSpoof});

  final bool loadFaceNet;
  final bool loadAntiSpoof;

  SendPort? _send;
  ReceivePort? _recv;
  Isolate? _isolate;
  final Map<int, Completer<MlResult>> _pending = {};
  int _nextId = 0;

  /// 'GPU' or 'CPU' (anti-spoof worker), for the stats line.
  String accelerator = 'CPU';

  bool get isReady => _send != null;

  Future<void> start({bool tryGpu = false}) async {
    final faceNet = loadFaceNet
        ? (await rootBundle.load('assets/models/MobileFaceNet.tflite')).buffer.asUint8List()
        : null;
    final antiSpoof = loadAntiSpoof
        ? (await rootBundle.load('assets/models/FaceAntiSpoofing.tflite')).buffer.asUint8List()
        : null;
    final recv = ReceivePort();
    _recv = recv;
    final ready = Completer<void>();
    recv.listen((msg) {
      if (msg is _Ready) {
        _send = msg.port;
        accelerator = msg.accelerator;
        if (!ready.isCompleted) ready.complete();
      } else if (msg is String && !ready.isCompleted) {
        ready.completeError(StateError(msg));
      } else if (msg is MlResult) {
        _pending.remove(msg.id)?.complete(msg);
      }
    });
    _isolate = await Isolate.spawn(
      _workerMain,
      _InitMsg(recv.sendPort, faceNet, antiSpoof, tryGpu),
      debugName: loadAntiSpoof ? 'ml_antispoof' : 'ml_facenet',
    );
    await ready.future;
  }

  Future<MlResult> process({
    required Nv21Frame frame,
    required CropSpec boxCrop,
    CropSpec? faceCrop,
    bool embed = false,
    bool spoof = false,
    bool thumb = false,
  }) {
    final id = _nextId++;
    final c = Completer<MlResult>();
    _pending[id] = c;
    _send!.send(MlRequest(
      id: id,
      nv21: TransferableTypedData.fromList([frame.bytes]),
      width: frame.width,
      height: frame.height,
      rowStride: frame.rowStride,
      rotation: frame.rotation,
      boxCrop: boxCrop,
      faceCrop: faceCrop,
      embed: embed && faceCrop != null && loadFaceNet,
      spoof: spoof && loadAntiSpoof,
      thumb: thumb,
    ));
    return c.future;
  }

  void dispose() {
    _isolate?.kill(priority: Isolate.immediate);
    _recv?.close();
    for (final c in _pending.values) {
      c.completeError(StateError('worker disposed'));
    }
    _pending.clear();
    _send = null;
  }
}

// ---------------------------------------------------------------------------
// Isolate side
// ---------------------------------------------------------------------------

const int _faceSize = 112;
const int _spoofSize = 256;
const int _thumbSize = 96;

void _workerMain(_InitMsg init) {
  final _Models models;
  try {
    models = _Models(init.faceNet, init.antiSpoof, init.tryGpu);
  } catch (e) {
    init.port.send('Failed to load models: $e');
    return;
  }
  final port = ReceivePort();
  init.port.send(_Ready(port.sendPort, models.accelerator));
  port.listen((msg) {
    if (msg is MlRequest) {
      MlResult res;
      try {
        res = models.run(msg);
      } catch (e) {
        res = MlResult(id: msg.id, error: '$e');
      }
      init.port.send(res);
    }
  });
}

class _Models {
  _Models(Uint8List? faceNetBytes, Uint8List? antiSpoofBytes, bool tryGpu) {
    if (faceNetBytes != null) {
      final fn = Interpreter.fromBuffer(faceNetBytes, options: InterpreterOptions()..threads = 4);
      fn.allocateTensors();
      faceNet = fn;
      faceBatch = fn.getInputTensors().first.shape.first; // [2,112,112,3]
    }
    if (antiSpoofBytes != null) {
      final cpu = Interpreter.fromBuffer(antiSpoofBytes, options: InterpreterOptions()..threads = 4);
      cpu.allocateTensors();
      final idx = _outputIndexes(cpu);
      clsIdx = idx[0];
      maskIdx = idx[1];
      Interpreter chosen = cpu;
      if (tryGpu) {
        final gpu = _tryGpu(antiSpoofBytes, cpu);
        if (gpu != null) {
          chosen = gpu;
          cpu.close();
          accelerator = 'GPU';
        }
      }
      antiSpoof = chosen;
    }
  }

  Interpreter? faceNet;
  Interpreter? antiSpoof;
  int faceBatch = 2;
  int clsIdx = 0;
  int maskIdx = 1;
  String accelerator = 'CPU';

  static List<int> _outputIndexes(Interpreter it) {
    final outs = it.getOutputTensors();
    int cls = 0;
    int mask = outs.length > 1 ? 1 : 0;
    for (int i = 0; i < outs.length; i++) {
      if (outs[i].name == 'Identity') cls = i;
      if (outs[i].name == 'Identity_1') mask = i;
    }
    return [cls, mask];
  }

  /// Builds a GPU (OpenCL, FP16) interpreter for the anti-spoof model and
  /// keeps it only if it (a) agrees with the CPU result on probe images and
  /// (b) is clearly faster. Any failure falls back to the CPU silently.
  Interpreter? _tryGpu(Uint8List bytes, Interpreter cpu) {
    Interpreter? gpu;
    try {
      final opts = InterpreterOptions()
        ..addDelegate(GpuDelegateV2(
          options: GpuDelegateOptionsV2(
            isPrecisionLossAllowed: true, // FP16 on the GPU
            inferencePreference: 1, // SUSTAINED_SPEED (called every frame)
            inferencePriority1: 2, // MIN_LATENCY
            // OpenCL only: unlike OpenGL it is not bound to one OS thread,
            // which matters inside a Dart isolate.
            experimentalFlags: const [2], // CL_ONLY
          ),
        ));
      gpu = Interpreter.fromBuffer(bytes, options: opts);
      gpu.allocateTensors();

      // (a) correctness: compare against the CPU on two different probes.
      for (final probe in [_probe(0), _probe(1)]) {
        final c = _spoofRaw(cpu, probe);
        final g = _spoofRaw(gpu, probe);
        if ((c.score - g.score).abs() > 0.05 || c.leaf != g.leaf) {
          gpu.close();
          return null;
        }
      }
      // (b) speed: keep the GPU only if it is at least 20% faster.
      final probe = _probe(0);
      int time(Interpreter it) {
        _spoofRaw(it, probe); // warm-up
        final sw = Stopwatch()..start();
        for (int i = 0; i < 3; i++) {
          _spoofRaw(it, probe);
        }
        return sw.elapsedMicroseconds;
      }

      if (time(gpu) < time(cpu) * 0.8) return gpu;
      gpu.close();
      return null;
    } catch (_) {
      try {
        gpu?.close();
      } catch (_) {}
      return null;
    }
  }

  /// Deterministic face-like probe input (smooth gradients + texture).
  static Float32List _probe(int variant) {
    final f = Float32List(_spoofSize * _spoofSize * 3);
    int i = 0;
    for (int y = 0; y < _spoofSize; y++) {
      for (int x = 0; x < _spoofSize; x++) {
        final dx = (x - 128) / 128.0, dy = (y - 120) / 128.0;
        final r2 = dx * dx + dy * dy;
        final skin = r2 < 0.55 ? 1.0 : 0.0;
        final tex = (((x * 7 + y * 13 + variant * 31) % 17) - 8) / 255.0;
        f[i++] = (0.25 + 0.55 * skin + tex + 0.1 * variant * dx).clamp(0.0, 1.0).toDouble();
        f[i++] = (0.20 + 0.40 * skin + tex).clamp(0.0, 1.0).toDouble();
        f[i++] = (0.20 + 0.30 * skin + tex - 0.1 * variant * dy).clamp(0.0, 1.0).toDouble();
      }
    }
    return f;
  }

  ({double score, int leaf}) _spoofRaw(Interpreter it, Float32List input) {
    it.getInputTensors().first.data = input.buffer.asUint8List();
    it.invoke();
    final outs = it.getOutputTensors();
    final cls = _readFloats(outs[clsIdx].data);
    final mask = _readFloats(outs[maskIdx].data);
    double score = 0;
    int leaf = 0;
    for (int i = 0; i < cls.length && i < mask.length; i++) {
      score += cls[i].abs() * mask[i];
      if (mask[i] > mask[leaf]) leaf = i;
    }
    return (score: score, leaf: leaf);
  }

  MlResult run(MlRequest r) {
    final frame = Nv21Frame(
      bytes: r.nv21.materialize().asUint8List(),
      width: r.width,
      height: r.height,
      rowStride: r.rowStride,
      rotation: r.rotation,
    );
    final sw = Stopwatch()..start();

    Float32List? embedding;
    Uint8List? thumb;
    int embedMs = 0;
    if (r.embed && faceNet != null && r.faceCrop != null) {
      final rgb = sampleRgb(frame, r.faceCrop!, _faceSize);
      embedding = _embed(rgb);
      embedMs = sw.elapsedMilliseconds;
    }
    if (r.thumb) {
      thumb = encodeBmp(sampleRgb(frame, r.boxCrop, _thumbSize), _thumbSize, _thumbSize);
    }

    double? spoof;
    int? lap;
    int spoofMs = 0;
    if (r.spoof && antiSpoof != null) {
      sw.reset();
      final rgb = sampleRgb(frame, r.boxCrop, _spoofSize);
      lap = laplacianScore(rgb, _spoofSize);
      final input = Float32List(rgb.length);
      for (int i = 0; i < rgb.length; i++) {
        input[i] = rgb[i] / 255.0;
      }
      spoof = _spoofRaw(antiSpoof!, input).score;
      spoofMs = sw.elapsedMilliseconds;
    }
    return MlResult(
      id: r.id,
      embedding: embedding,
      spoofScore: spoof,
      laplacian: lap,
      thumbBmp: thumb,
      embedMs: embedMs,
      spoofMs: spoofMs,
    );
  }

  /// MobileFaceNet expects (x - 127.5) / 128. The model has a fixed batch of
  /// 2, so slot 0 holds the face and slot 1 its mirror image; averaging both
  /// embeddings (flip test-time augmentation) improves robustness for free.
  Float32List _embed(Uint8List rgb) {
    final net = faceNet!;
    const px = _faceSize * _faceSize;
    final input = Float32List(faceBatch * px * 3);
    for (int y = 0; y < _faceSize; y++) {
      for (int x = 0; x < _faceSize; x++) {
        final s = (y * _faceSize + x) * 3;
        for (int c = 0; c < 3; c++) {
          input[s + c] = (rgb[s + c] - 127.5) / 128.0;
        }
        if (faceBatch > 1) {
          final d1 = px * 3 + (y * _faceSize + (_faceSize - 1 - x)) * 3;
          for (int c = 0; c < 3; c++) {
            input[d1 + c] = (rgb[s + c] - 127.5) / 128.0;
          }
        }
      }
    }
    net.getInputTensors().first.data = input.buffer.asUint8List();
    net.invoke();
    final out = _readFloats(net.getOutputTensors().first.data);
    final dim = out.length ~/ faceBatch;
    final e0 = l2Normalize(Float32List.sublistView(out, 0, dim));
    if (faceBatch == 1) return e0;
    final e1 = l2Normalize(Float32List.sublistView(out, dim, 2 * dim));
    final sum = Float32List(dim);
    for (int i = 0; i < dim; i++) {
      sum[i] = e0[i] + e1[i];
    }
    return l2Normalize(sum);
  }

  static Float32List _readFloats(Uint8List bytes) =>
      Uint8List.fromList(bytes).buffer.asFloat32List();
}
