import 'package:flutter/foundation.dart';

import '../core/settings.dart';
import 'face_repository.dart';
import 'ml_worker.dart';

/// Tiny service locator: repository, two ML workers (run in parallel), settings.
class AppServices {
  AppServices._();

  static final FaceRepository repo = FaceRepository();

  /// MobileFaceNet (identity embeddings).
  static final MlWorker faceWorker = MlWorker(loadFaceNet: true, loadAntiSpoof: false);

  /// Anti-spoof CNN (GPU when available and verified, else CPU).
  static final MlWorker spoofWorker = MlWorker(loadFaceNet: false, loadAntiSpoof: true);

  static final ValueNotifier<AppSettings> settings = ValueNotifier(const AppSettings());

  static bool _workersStarted = false;

  /// True once a GPU start-up crash was detected; the GPU stays off until the
  /// user re-enables it in Settings.
  static bool gpuDisabledAfterCrash = false;

  static Future<void> init() async {
    await repo.open();
    settings.value = await repo.loadSettings();
    if (_workersStarted) return;

    // Crash guard: a GPU driver can crash natively (uncatchable). We mark the
    // attempt before starting and clear it afterwards; if the app died midway,
    // the mark is still there on the next launch and the GPU is skipped.
    final crashedBefore = await repo.getFlag('gpu_probe') == 'started';
    if (crashedBefore) await repo.setFlag('gpu_disabled_after_crash', 'true');
    gpuDisabledAfterCrash = await repo.getFlag('gpu_disabled_after_crash') == 'true';
    final tryGpu = settings.value.useGpu && !gpuDisabledAfterCrash;
    if (tryGpu) await repo.setFlag('gpu_probe', 'started');

    await Future.wait([faceWorker.start(), spoofWorker.start(tryGpu: tryGpu)]);
    await repo.setFlag('gpu_probe', 'done');
    _workersStarted = true;
  }

  /// Settings switch for the GPU. Switching it on after a start-up crash
  /// gives the GPU another chance on the next app start.
  static Future<void> setGpuEnabled(bool enabled) async {
    if (enabled && gpuDisabledAfterCrash) {
      gpuDisabledAfterCrash = false;
      await repo.setFlag('gpu_disabled_after_crash', 'false');
    }
    await updateSettings(settings.value.copyWith(useGpu: enabled));
  }

  static Future<void> updateSettings(AppSettings s) async {
    settings.value = s;
    await repo.saveSettings(s);
  }
}
