import csv
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import nbformat
import torch
from scripts.generate_ch15_figures import FIGURES
from scripts.generate_benchmark_figures import FIGURES as MEASURED_FIGURES
from scripts.run_attention_benchmark import run_benchmarks
from src.benchmarking import *
from src.complexity import complexity_state
from src.explorers import benchmark_selection,complexity_options,online_explorer


def read_json(path):
    def forbidden(x):
        raise ValueError(f"Non-JSON value {x}")
    return json.loads(Path(path).read_text(),parse_constant=forbidden)


class TimingTests(unittest.TestCase):
    def test_time_units_and_cuda_synchronization(self):
        with patch("src.benchmarking.time.perf_counter_ns",side_effect=[1_000,3_001_000]):
            self.assertEqual(measure_call(lambda:None,torch.device("cpu"),"perf_counter"),3.)
        with patch("torch.cuda.synchronize") as sync:
            device=torch.device("cuda:0")
            def work():
                self.assertEqual(sync.call_count,1)
            measure_call(work,device,"synchronized_wall")
            self.assertEqual(sync.call_count,2)

    def test_cuda_events_record_on_selected_stream(self):
        from unittest.mock import MagicMock
        ev1,ev2=MagicMock(),MagicMock()
        ev1.elapsed_time.return_value=2.75
        stream=object()
        device=torch.device("cuda:1")
        with patch("torch.cuda.synchronize"),patch("torch.cuda.device"), \
                patch("torch.cuda.current_stream",return_value=stream),patch("torch.cuda.Event",side_effect=[ev1,ev2]):
            self.assertEqual(measure_call(lambda:None,device,"cuda_event"),2.75)
        ev1.record.assert_called_once_with(stream)
        ev2.record.assert_called_once_with(stream)
        ev2.synchronize.assert_called_once()
        ev1.elapsed_time.assert_called_once_with(ev2)

    def test_statistics_and_percentile_policy(self):
        case=latency_statistics([1,2,3,4,5])
        self.assertEqual(case["median_latency_ms"],3)
        self.assertEqual(case["mean_latency_ms"],3)
        self.assertEqual(case["iqr_latency_ms"],2)
        self.assertEqual(case["std_latency_ms"],2.5**.5)
        self.assertIsNone(case["p95_latency_ms"])
        self.assertAlmostEqual(latency_statistics(list(range(1,21)))["p95_latency_ms"],19.05)

    def test_interleave_and_cache_reset(self):
        state={"length":4}
        def setup():
            state["length"]=4
        def append():
            self.assertEqual(state["length"],4)
            state["length"]+=1
        cfg=dict(seed=42,device="cpu",warmup_iterations=2,measured_iterations=4)
        samples,order,errors=interleaved_samples({"dynamic":(setup,append),"preallocated":(setup,append)},cfg,
                                                  method="perf_counter")
        self.assertEqual(len(order),4)
        self.assertTrue(all(set(x)==set(samples) for x in order))
        self.assertEqual([len(x) for x in samples.values()],[4,4])
        self.assertFalse(errors)

    def test_strict_json(self):
        with tempfile.TemporaryDirectory() as dest:
            p=Path(dest)/"strict.json"
            dump_json(p,{"unknown":None})
            self.assertIsNone(read_json(p)["unknown"])
            with self.assertRaises(ValueError):
                dump_json(p,{"bad":float("nan")})

    def test_cuda_unavailable_configuration(self):
        cfg=read_json("configs/benchmark-cuda.json")
        cfg.update(mode="test",sequence_lengths=[32],dtype_candidates=["float32"])
        with patch("torch.cuda.is_available",return_value=False):
            _,rows,raw,_=run_benchmarks(cfg)
        self.assertTrue(rows)
        self.assertFalse(raw)
        self.assertTrue(all(r["status"]=="NOT TESTED" and r["median_latency_ms"] is None for r in rows))

    def test_cuda_preflight_bound(self):
        cfg=read_json("configs/benchmark-cuda.json")
        cfg.update(mode="test",sequence_lengths=[4096],dtype_candidates=["float32"],cuda_budget_bytes=1)
        env={"cuda_available":True,"cuda_device":"mock","software":{"pytorch":"mock"}}
        with patch("scripts.run_attention_benchmark.environment",return_value=env), \
                patch("torch.cuda.mem_get_info",return_value=(2**30,2**31)):
            _,rows,raw,_=run_benchmarks(cfg)
        self.assertTrue(rows)
        self.assertFalse(raw)
        self.assertTrue(all(r["status"]=="SKIPPED_PREFLIGHT" for r in rows))

    def test_archive_is_traceable(self):
        items=read_json("results/benchmark-results.json")["observations"]
        raw=read_json("results/raw-timing-samples.json")
        all_ids={r["experiment_id"] for r in items}
        self.assertEqual(len(all_ids),len(items))
        self.assertEqual(set(raw["samples"]),{r["experiment_id"] for r in items if r["status"]=="PASS"})
        with Path("results/benchmark-results.csv").open(newline="") as f:
            self.assertEqual({r["experiment_id"] for r in csv.DictReader(f)},all_ids)
        for r in items:
            self.assertEqual(set(r),set(FIELDS))
            if r["status"]=="PASS":
                samples=raw["samples"][r["experiment_id"]]
                self.assertEqual(len(samples),r["measured_iterations"])
                self.assertEqual(latency_statistics(samples)["median_latency_ms"],r["median_latency_ms"])
            elif r["status"]=="UNSUPPORTED":
                self.assertIsNone(r["median_latency_ms"])
                self.assertIsNone(r["observed_backend"])
                self.assertTrue(r["error_message"])
            if r["observed_backend"] is not None:
                self.assertTrue(r["requested_backend"])
                self.assertIn("_scaled_dot_product",r["observed_backend"])
        self.assertEqual(sum(len(names) for trial in raw["trial_orders"].values() for names in trial),
                         sum(len(s) for s in raw["samples"].values()))

    def test_explorer_callbacks(self):
        self.assertEqual(complexity_options(12),(1,2,3,4,6,12))
        self.assertEqual(complexity_state(h_kv=4)["kv_reduction_factor"],8)
        expected=[3.,2.]
        from math import log
        for order in ("forward","reverse"):
            z=online_explorer([log(i) for i in (1,2,3,4)],[[1,4],[2,3],[3,2],[4,1]],3,order)
            self.assertLess(z["max_error"],1e-12)
            for a,b in zip(z["output"],expected):
                self.assertAlmostEqual(a,b)
        rows=read_json("results/benchmark-results.json")["observations"]
        self.assertEqual(benchmark_selection(rows,"Auto","prefill-like",128,"cpu","float32","Auto")[0]["status"],"PASS")
        self.assertEqual(benchmark_selection(rows,"Auto","prefill-like",128,"cuda","float32","Auto")[0]["status"],"NOT TESTED")

    def test_notebook_embedding_matches_sources(self):
        nb=nbformat.read("notebooks/lab09-attention-efficiency-benchmark.ipynb",as_version=4)
        nbformat.validate(nb)
        self.assertTrue(all(c.execution_count is not None for c in nb.cells if c.cell_type=="code"))
        for name,sha256 in nb.metadata.embedded_sha256.items():
            self.assertEqual(hashlib.sha256(Path(name).read_bytes()).hexdigest(),sha256)

    def test_pngs_and_numerical_source(self):
        from scripts.generate_ch15_figures import dense_memory,plt
        data=read_json("results/numerical-verification.json")
        fig=dense_memory(data)
        self.assertEqual(list(fig.axes[0].lines[0].get_ydata()),[x/1024 for x in data["complexity"]["attention_mib"]])
        plt.close(fig)
        self.assertEqual(len(FIGURES),12)
        for folder,files in (("ch15",FIGURES),("lab09",MEASURED_FIGURES)):
            path=Path("assets/figures")/folder
            self.assertEqual({p.name for p in path.glob("*.png")},set(files))
            for name in files:
                header=(path/name).read_bytes()[:24]
                self.assertEqual(header[:8],b"\x89PNG\r\n\x1a\n")
                self.assertEqual(struct.unpack(">II",header[16:24]),(4800,2700))

