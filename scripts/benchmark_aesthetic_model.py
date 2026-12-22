"""Measure one registered aesthetic model in a fresh, CPU-only process."""

import argparse
import importlib.metadata
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from threading import Event, Lock, Thread

from visual_asset_intelligence.evaluation.model_benchmark import (
    MODEL_NAMES,
    BenchmarkRow,
    MemoryEvidence,
    ModelBenchmarkRun,
    envelope,
    verified_selection,
)
from visual_asset_intelligence.mlops.evidence import canonical_digest
from visual_asset_intelligence.mlops.registry import (
    DEFAULT_REGISTRY_DIR,
    DEFAULT_SCENE_CHECKPOINT,
    DEFAULT_STUDENT_CHECKPOINT,
    DEFAULT_TEACHER_CHECKPOINT,
    ModelRegistry,
    build_student_record,
    build_teacher_record,
    fingerprint_source,
)
from visual_asset_intelligence.recommendation.attribute_normalization import (
    ATTRIBUTE_RANGES,
)

BENCHMARK_SOURCES = (
    "scripts/benchmark_aesthetic_model.py",
    "scripts/compare_aesthetic_models.py",
    "src/visual_asset_intelligence/evaluation/model_benchmark.py",
    "src/visual_asset_intelligence/evaluation/aesthetic_metrics.py",
    "src/visual_asset_intelligence/evaluation/context_metrics.py",
    "src/visual_asset_intelligence/evaluation/ground_truth.py",
    "src/visual_asset_intelligence/evaluation/performance_metrics.py",
    "src/visual_asset_intelligence/datasets/manifest.py",
    "src/visual_asset_intelligence/recommendation/attribute_normalization.py",
    "src/visual_asset_intelligence/mlops/evidence.py",
    "src/visual_asset_intelligence/mlops/registry.py",
)


def code_digest(root):
    return canonical_digest(
        {name: fingerprint_source(root, name).sha256 for name in BENCHMARK_SOURCES}
    )


def current_record(args, root):
    if args.model == "teacher":
        current = build_teacher_record(root)
    else:
        current = build_student_record(root, expected_sha256=args.expected_sha256)
    if current.model_version != f"sha256-{args.expected_sha256}":
        raise ValueError("Selected checkpoint does not match the pinned SHA256.")
    return ModelRegistry(args.registry_dir).verify(
        args.pipeline_version or current.pipeline_version, current
    )


def write_json(path, data, overwrite=False):
    """Write completed evidence atomically; failed runs publish no success report."""
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except Exception:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class RSSSampler:
    """Sample current-process resident memory, including load and measured phases."""

    def __init__(self, process, interval=0.05):
        self.process = process
        self.interval = interval
        self.lock = Lock()
        self.stop_event = Event()
        self.baseline = self._current()
        self.peak = self.baseline
        self.measured_peak = 0.0
        self.measuring = False
        self.worker = Thread(target=self._loop, daemon=True)

    def _current(self):
        return self.process.memory_info().rss / 1024**2

    def _sample(self):
        with self.lock:
            value = self._current()
            self.peak = max(self.peak, value)
            if self.measuring:
                self.measured_peak = max(self.measured_peak, value)

    def _loop(self):
        while not self.stop_event.wait(self.interval):
            self._sample()

    def __enter__(self):
        self.worker.start()
        return self

    def begin_measurement(self):
        with self.lock:
            self.measuring = True
        self._sample()

    def end_measurement(self):
        self._sample()
        with self.lock:
            self.measuring = False

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop_event.set()
        self.worker.join()
        self._sample()

    def evidence(self):
        return MemoryEvidence(
            baseline_rss_mib=self.baseline,
            peak_load_warmup_and_run_rss_mib=self.peak,
            peak_measured_rss_mib=self.measured_peak,
            sample_interval_ms=self.interval * 1000,
        )


def runtime_metadata(torch, cv2, psutil):
    packages = (
        "torch",
        "torchvision",
        "timm",
        "albumentations",
        "opencv-python-headless",
        "numpy",
        "scipy",
        "scikit-learn",
        "pillow",
        "psutil",
    )
    versions = {
        f"package.{name}": importlib.metadata.version(name) for name in packages
    }
    return {
        **versions,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "processor_identifier": os.getenv("PROCESSOR_IDENTIFIER", ""),
        "logical_cpu_count": str(psutil.cpu_count()),
        "total_ram_bytes": str(psutil.virtual_memory().total),
        "torch_version": str(torch.__version__),
        "torch_threads": str(torch.get_num_threads()),
        "torch_interop_threads": str(torch.get_num_interop_threads()),
        "opencv_threads": str(cv2.getNumThreads()),
        "omp_num_threads": os.getenv("OMP_NUM_THREADS", ""),
        "mkl_num_threads": os.getenv("MKL_NUM_THREADS", ""),
    }


def measure_one(sample, root, classifier, predictor, record, tta_views):
    from visual_asset_intelligence.preprocessing.image import load_rgb_image

    start = time.perf_counter_ns()
    image = load_rgb_image(root / sample["relative_path"])
    decoded = time.perf_counter_ns()
    scene = classifier.predict(image)
    classified = time.perf_counter_ns()
    prediction = predictor.predict(image, scene["class_index"])
    end = time.perf_counter_ns()
    if (
        prediction["model_name"] != record.descriptor.model_name
        or prediction["model_version"] != record.model_version
        or prediction["scene_index"] != scene["class_index"]
        or prediction["tta_views"] != tta_views
    ):
        raise RuntimeError("Predictor returned inconsistent model or scene evidence.")
    return BenchmarkRow(
        asset_id=sample["asset_id"],
        scene_label=scene["label"],
        scene_index=scene["class_index"],
        scene_confidence=scene["confidence"],
        overall_score=prediction["overall_score"],
        attributes=prediction["attributes"],
        decode_ms=(decoded - start) / 1e6,
        scene_ms=(classified - decoded) / 1e6,
        aesthetic_ms=(end - classified) / 1e6,
        pipeline_ms=(end - start) / 1e6,
    )


def run(args):
    root = Path.cwd()
    if args.threads < 1 or args.warmup < 1:
        raise ValueError("Threads and warm-up must be positive.")
    if not args.plan_only and args.output is None:
        raise ValueError("An output report path is required.")
    if not args.plan_only and args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {args.output}")
    dataset, samples = verified_selection(args.manifest, root, args.seed, args.limit)
    if args.warmup > len(samples):
        raise ValueError("Warm-up count exceeds selected images.")
    record = current_record(args, root)
    benchmark_digest = code_digest(root)
    print("Manifest SHA256:", dataset.manifest_sha256)
    print("Model:", args.model, record.descriptor.model_name)
    print("Model version:", record.model_version)
    print("Pipeline version:", record.pipeline_version)
    print("Selected images:", len(samples), "/", len(dataset.records))
    print("Warm-up images:", args.warmup)
    print("First asset:", samples[0]["asset_id"])
    print("Last asset:", samples[-1]["asset_id"])
    print("Benchmark code SHA256:", benchmark_digest)
    if args.plan_only:
        print("BENCHMARK PLAN VERIFIED (NO MODEL LOADING OR OUTPUT WRITES)")
        return

    import cv2
    import psutil
    import torch

    from visual_asset_intelligence.models.scene.classifier import SceneClassifier

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(args.threads)
    if args.model == "teacher":
        from visual_asset_intelligence.models.iaqa.predictor import IAQAPredictor
    else:
        from visual_asset_intelligence.models.hybrid_student.predictor import (
            HybridStudentPredictor,
        )

    metadata = runtime_metadata(torch, cv2, psutil)
    print("Available RAM GiB:", round(psutil.virtual_memory().available / 1024**3, 2))
    with RSSSampler(psutil.Process()) as sampler:
        start = time.perf_counter()
        classifier = SceneClassifier(DEFAULT_SCENE_CHECKPOINT, device="cpu")
        if args.model == "teacher":
            predictor = IAQAPredictor(DEFAULT_TEACHER_CHECKPOINT, device="cpu")
            size = predictor.config.img_size
            tta = 2 if predictor.config.use_tta == 2 else 1
            steps = None
            expected_scales = {
                name: "0-1" if lower == 0 else "-1-1"
                for name, (lower, _) in ATTRIBUTE_RANGES.items()
            }
            if predictor.config.attribute_scales != expected_scales:
                raise RuntimeError("Teacher attribute scales differ from references.")
        else:
            predictor = HybridStudentPredictor(
                DEFAULT_STUDENT_CHECKPOINT, expected_sha256=args.expected_sha256
            )
            size = predictor.config.student_size
            tta = predictor.config.tta_views
            steps = predictor.config.time_steps
        load_ms = (time.perf_counter() - start) * 1000
        if (
            predictor.model_name != MODEL_NAMES[args.model]
            or predictor.model_version != record.model_version
        ):
            raise RuntimeError("Loaded checkpoint identity mismatch.")
        parameters = sum(p.numel() for p in predictor.model.parameters())
        scene_parameters = sum(p.numel() for p in classifier.model.parameters())
        print("Aesthetic parameters:", parameters)
        print("Scene classifier parameters:", scene_parameters)
        print("Model load ms:", round(load_ms, 2))
        for sample in samples[: args.warmup]:
            measure_one(sample, root, classifier, predictor, record, tta)
        print("Warm-up completed.")

        rows = []
        sampler.begin_measurement()
        start = time.perf_counter()
        for index, sample in enumerate(samples, start=1):
            rows.append(measure_one(sample, root, classifier, predictor, record, tta))
            if index % 50 == 0 or index == len(samples):
                seconds = time.perf_counter() - start
                print(f"[{index}/{len(samples)}] elapsed={seconds:.1f}s")
        elapsed = time.perf_counter() - start
        sampler.end_measurement()

    # Do not publish completed evidence if inputs changed during a long run.
    verified, selected = verified_selection(args.manifest, root, args.seed, args.limit)
    if (
        verified.manifest_sha256 != dataset.manifest_sha256
        or selected != samples
        or current_record(args, root) != record
        or code_digest(root) != benchmark_digest
    ):
        raise RuntimeError("Benchmark inputs or implementation changed during the run.")
    completed = ModelBenchmarkRun(
        model=args.model,
        registry=record,
        manifest_sha256=dataset.manifest_sha256,
        benchmark_code_sha256=benchmark_digest,
        manifest_count=len(dataset.records),
        selection_seed=args.seed,
        sample_limit=args.limit,
        warmup_count=args.warmup,
        threads=args.threads,
        runtime=metadata,
        aesthetic_parameters=parameters,
        scene_parameters=scene_parameters,
        image_size=size,
        tta_views=tta,
        time_steps=steps,
        model_load_ms=load_ms,
        memory=sampler.evidence(),
        elapsed_seconds=elapsed,
        records=rows,
    )
    raw = envelope(completed)
    write_json(args.output, raw, args.overwrite)
    print("Sampled process peak RSS MiB:", sampler.peak)
    print("Measured peak RSS MiB:", sampler.measured_peak)
    print("Measured elapsed seconds:", elapsed)
    print("Evidence SHA256:", raw["evidence_sha256"])
    print("Report:", args.output)
    print("MODEL BENCHMARK COMPLETED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_NAMES), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--pipeline-version")
    parser.add_argument("--registry-dir", type=Path, default=DEFAULT_REGISTRY_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
