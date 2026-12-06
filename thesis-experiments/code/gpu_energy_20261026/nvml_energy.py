"""NVML energy/power measurement for gpu-energy-20261026. Standard library only.

* NVML: pynvml (nvidia-ml-py) when importable, else ctypes on libnvidia-ml.so.1; same interface.
* Sampler: a separate process (`python nvml_energy.py sample ...`) polls nvmlDeviceGetPowerUsage every
  ~10 ms, the total-energy counter every 10th sample, and clocks / temperature / utilisation /
  P-state / compute processes every 100th sample; it never creates a CUDA context, so it does not
  appear in the GPU's compute-process list and holds no GIL in the measured process.
* cotenants(): nvidia-smi --query-compute-apps for the measured GPU UUID; any PID other than the
  measuring process makes the arm invalid.
* window_metrics(): energy from the counter difference (primary) and from integrated sampled power
  (cross-check), with the gates of the protocol.
"""
from __future__ import annotations
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

CLOCK_GRAPHICS, CLOCK_SM, CLOCK_MEM = 0, 1, 2


class _Utilization(ctypes.Structure):
    _fields_ = [('gpu', ctypes.c_uint), ('memory', ctypes.c_uint)]


class _Process(ctypes.Structure):  # nvmlProcessInfo_t (v2 layout, used by *_v3 calls)
    _fields_ = [('pid', ctypes.c_uint), ('usedGpuMemory', ctypes.c_ulonglong),
                ('gpuInstanceId', ctypes.c_uint), ('computeInstanceId', ctypes.c_uint)]


class NVML:
    """Minimal NVML facade. backend='auto' prefers pynvml, falls back to ctypes."""

    def __init__(self, backend='auto'):
        self.backend, self._p, self._lib = None, None, None
        if backend in ('auto', 'pynvml'):
            try:
                import pynvml
                pynvml.nvmlInit()
                self._p, self.backend = pynvml, 'pynvml'
            except Exception:
                if backend == 'pynvml':
                    raise
        if self.backend is None:
            self._lib = ctypes.CDLL('libnvidia-ml.so.1')
            self._check(self._lib.nvmlInit_v2(), 'nvmlInit_v2')
            self.backend = 'ctypes'

    def _check(self, code, what):
        if code != 0:
            raise RuntimeError(f'NVML {what} failed with code {code}')

    def shutdown(self):
        if self._p:
            self._p.nvmlShutdown()
        else:
            self._lib.nvmlShutdown()

    def handle(self, uuid):
        if self._p:
            return self._p.nvmlDeviceGetHandleByUUID(uuid)
        h = ctypes.c_void_p()
        self._check(self._lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(h)), 'GetHandleByUUID')
        return h

    def driver(self):
        if self._p:
            value = self._p.nvmlSystemGetDriverVersion()
            return value.decode() if isinstance(value, bytes) else value
        buf = ctypes.create_string_buffer(96)
        self._check(self._lib.nvmlSystemGetDriverVersion(buf, 96), 'GetDriverVersion')
        return buf.value.decode()

    def name(self, h):
        if self._p:
            value = self._p.nvmlDeviceGetName(h)
            return value.decode() if isinstance(value, bytes) else value
        buf = ctypes.create_string_buffer(96)
        self._check(self._lib.nvmlDeviceGetName(h, buf, 96), 'GetName')
        return buf.value.decode()

    def _uint(self, fn, h, *args):
        value = ctypes.c_uint()
        self._check(getattr(self._lib, fn)(h, *args, ctypes.byref(value)), fn)
        return value.value

    def energy_mj(self, h):
        if self._p:
            return int(self._p.nvmlDeviceGetTotalEnergyConsumption(h))
        value = ctypes.c_ulonglong()
        self._check(self._lib.nvmlDeviceGetTotalEnergyConsumption(h, ctypes.byref(value)), 'GetTotalEnergyConsumption')
        return int(value.value)

    def power_mw(self, h):
        return int(self._p.nvmlDeviceGetPowerUsage(h)) if self._p else self._uint('nvmlDeviceGetPowerUsage', h)

    def power_limit_mw(self, h):
        return int(self._p.nvmlDeviceGetEnforcedPowerLimit(h)) if self._p else self._uint('nvmlDeviceGetEnforcedPowerLimit', h)

    def clock(self, h, kind):
        return int(self._p.nvmlDeviceGetClockInfo(h, kind)) if self._p else self._uint('nvmlDeviceGetClockInfo', h, ctypes.c_int(kind))

    def temperature(self, h):
        return int(self._p.nvmlDeviceGetTemperature(h, 0)) if self._p else self._uint('nvmlDeviceGetTemperature', h, ctypes.c_int(0))

    def pstate(self, h):
        if self._p:
            return int(self._p.nvmlDeviceGetPerformanceState(h))
        value = ctypes.c_int()
        self._check(self._lib.nvmlDeviceGetPerformanceState(h, ctypes.byref(value)), 'GetPerformanceState')
        return value.value

    def utilization(self, h):
        if self._p:
            u = self._p.nvmlDeviceGetUtilizationRates(h)
            return int(u.gpu), int(u.memory)
        u = _Utilization()
        self._check(self._lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(u)), 'GetUtilizationRates')
        return u.gpu, u.memory

    def processes(self, h):
        """Compute-process PIDs on the device, or None when the query is unsupported."""
        try:
            if self._p:
                return sorted(int(p.pid) for p in self._p.nvmlDeviceGetComputeRunningProcesses(h))
            fn = self._lib.nvmlDeviceGetComputeRunningProcesses_v3
            count = ctypes.c_uint(0)
            code = fn(h, ctypes.byref(count), None)
            if code == 0:
                return []
            if code != 7:  # NVML_ERROR_INSUFFICIENT_SIZE
                return None
            size = count.value + 8
            array = (_Process * size)()
            count = ctypes.c_uint(size)
            if fn(h, ctypes.byref(count), array) != 0:
                return None
            return sorted(int(array[i].pid) for i in range(count.value))
        except Exception:
            return None


def snapshot(nv, h):
    value = {'power_W': nv.power_mw(h) / 1000.0, 'energy_mJ': nv.energy_mj(h), 'temperature_C': nv.temperature(h),
             'sm_clock_MHz': nv.clock(h, CLOCK_SM), 'mem_clock_MHz': nv.clock(h, CLOCK_MEM),
             'graphics_clock_MHz': nv.clock(h, CLOCK_GRAPHICS), 'pstate': nv.pstate(h),
             'utilization_gpu_pct': nv.utilization(h)[0], 'processes': nv.processes(h)}
    return value


SMI_QUERY = ['--query-compute-apps=gpu_uuid,pid,process_name,used_memory', '--format=csv,noheader,nounits']


def cotenants(uuid, own_pids, smi='nvidia-smi'):
    """nvidia-smi compute apps on the measured GPU. Returns {'ok', 'foreign', 'rows', 'error'}."""
    try:
        text = subprocess.run([smi] + SMI_QUERY, capture_output=True, text=True, timeout=30).stdout
    except Exception as error:
        return {'ok': False, 'foreign': None, 'rows': [], 'error': f'nvidia-smi unavailable: {error}'}
    return parse_cotenants(text, uuid, own_pids)


def cotenants_start(smi='nvidia-smi'):
    """Non-blocking variant for a mid-window check; finish with cotenants_finish."""
    try:
        return subprocess.Popen([smi] + SMI_QUERY, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except Exception:
        return None


def cotenants_finish(proc, uuid, own_pids):
    if proc is None:
        return {'ok': False, 'foreign': None, 'rows': [], 'error': 'nvidia-smi unavailable'}
    try:
        text, _ = proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        return {'ok': False, 'foreign': None, 'rows': [], 'error': 'nvidia-smi timed out'}
    return parse_cotenants(text, uuid, own_pids)


def parse_cotenants(text, uuid, own_pids):
    rows = [[c.strip() for c in line.split(',')] for line in text.splitlines() if line.strip()]
    mine = [r for r in rows if r and r[0] == uuid]
    foreign = sorted({int(r[1]) for r in mine if r[1].isdigit() and int(r[1]) not in own_pids})
    unparsed = [r for r in mine if not (len(r) > 1 and r[1].isdigit())]
    return {'ok': not foreign and not unparsed, 'foreign': foreign, 'rows': mine, 'unparsed': unparsed, 'error': None}


# ------------------------------------------------------------------ sampler process
def sample_main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--uuid', required=True)
    parser.add_argument('--interval', type=float, default=0.01)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stop', type=Path, required=True)
    parser.add_argument('--ready', type=Path, required=True)
    parser.add_argument('--backend', default='auto')
    parser.add_argument('--max-seconds', type=float, default=600)
    args = parser.parse_args(argv)
    nv = NVML(args.backend)
    h = nv.handle(args.uuid)
    power, energy, slow = [], [], []
    started = time.monotonic_ns()
    i = 0
    try:
        while True:
            t = time.monotonic_ns()
            power.append((t, nv.power_mw(h)))
            if i % 10 == 0:
                energy.append((time.monotonic_ns(), nv.energy_mj(h)))
            if i % 100 == 0:
                s = snapshot(nv, h)
                s['t_ns'] = time.monotonic_ns()
                slow.append(s)
            if i == 0:
                args.ready.write_text('ready', encoding='utf-8')
            i += 1
            if args.stop.exists() or (t - started) / 1e9 > args.max_seconds:
                break
            delay = args.interval - (time.monotonic_ns() - t) / 1e9
            if delay > 0:
                time.sleep(delay)
    finally:
        tmp = args.out.with_suffix('.tmp')
        tmp.write_text(json.dumps({'backend': nv.backend, 'interval_s': args.interval, 'power_mW': power,
                                   'energy_mJ': energy, 'slow': slow}), encoding='utf-8')
        tmp.replace(args.out)
        nv.shutdown()


class Sampler:
    """Start/stop the sampler process around a measured window."""

    def __init__(self, uuid, work, label, interval, backend='auto', python=sys.executable):
        self.work = Path(work)
        self.out = self.work / f'{label}-samples.json'
        self.stop_file, self.ready = self.work / f'{label}.stop', self.work / f'{label}.ready'
        self.command = [python, '-u', str(Path(__file__).resolve()), 'sample', '--uuid', uuid,
                        '--interval', str(interval), '--out', str(self.out), '--stop', str(self.stop_file),
                        '--ready', str(self.ready), '--backend', backend]
        self.proc = None

    def __enter__(self):
        for p in (self.stop_file, self.ready, self.out):
            if p.exists():
                p.unlink()
        self.proc = subprocess.Popen(self.command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        deadline = time.monotonic() + 30
        while not self.ready.exists():
            if self.proc.poll() is not None:
                raise RuntimeError('NVML sampler exited: ' + self.proc.stderr.read().decode(errors='replace')[-2000:])
            if time.monotonic() > deadline:
                self.proc.kill()
                raise RuntimeError('NVML sampler did not become ready')
            time.sleep(0.01)
        return self

    def __exit__(self, *exc):
        self.stop_file.write_text('stop', encoding='utf-8')
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            raise RuntimeError('NVML sampler did not stop')
        if self.proc.returncode != 0:
            raise RuntimeError('NVML sampler failed: ' + self.proc.stderr.read().decode(errors='replace')[-2000:])
        return False

    def samples(self):
        return json.loads(self.out.read_text(encoding='utf-8'))


# ------------------------------------------------------------------ accounting
def _percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    k = (len(ordered) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def window_metrics(t0_ns, t1_ns, e0_mj, e1_mj, images, samples, protocol, own_pids, cotenant_checks):
    """Metrics and gates for one measured window. Gates are listed in `gates`; `valid` = all passed."""
    duration = (t1_ns - t0_ns) / 1e9
    energy_j = (e1_mj - e0_mj) / 1000.0
    power = [(t, mw / 1000.0) for t, mw in samples['power_mW'] if t0_ns <= t <= t1_ns]
    integrated = sum((b[0] - a[0]) / 1e9 * (a[1] + b[1]) / 2 for a, b in zip(power, power[1:]))
    covered = (power[-1][0] - power[0][0]) / 1e9 if len(power) > 1 else 0.0
    intervals = [(b[0] - a[0]) / 1e6 for a, b in zip(power, power[1:])]
    counter = [e for t, e in samples['energy_mJ']]
    slow = [s for s in samples['slow'] if t0_ns <= s['t_ns'] <= t1_ns] or samples['slow'][-1:]
    nvml_foreign = sorted({p for s in samples['slow'] for p in (s.get('processes') or []) if p not in own_pids})
    nvml_process_query = any(s.get('processes') is not None for s in samples['slow'])
    smi_foreign = sorted({p for c in cotenant_checks for p in (c.get('foreign') or [])})
    expected = duration / protocol['sample_interval_s']
    gates = {
        'energy_counter_finite': all(math.isfinite(v) for v in (e0_mj, e1_mj, energy_j)),
        'energy_counter_increased': e1_mj > e0_mj,
        'energy_counter_monotonic_in_samples': all(b >= a for a, b in zip(counter, counter[1:])),
        'duration_at_least_target': duration >= protocol['min_duration_s'],
        'no_foreign_process_nvidia_smi': all(c.get('ok') for c in cotenant_checks) and not smi_foreign,
        'no_foreign_process_nvml': not nvml_foreign,
        'power_samples_sufficient': len(power) >= protocol['min_sample_fraction'] * expected,
    }
    value = {
        'duration_s': duration, 'images': images, 'images_per_s': images / duration if duration > 0 else None,
        'energy_J_counter': energy_j, 'mean_power_W_counter': energy_j / duration if duration > 0 else None,
        'J_per_image_gross': energy_j / images if images else None,
        'energy_J_sampled_integral': integrated, 'sampled_coverage_s': covered,
        'mean_power_W_sampled': statistics.fmean(p for _, p in power) if power else None,
        'power_W_p05_p50_p95': [_percentile([p for _, p in power], q) for q in (.05, .5, .95)],
        'power_samples': len(power), 'sample_interval_ms_median': statistics.median(intervals) if intervals else None,
        'counter_vs_sampled_rel_diff': abs(energy_j - integrated) / energy_j if energy_j > 0 and covered > 0 else None,
        'sm_clock_MHz_median': statistics.median(s['sm_clock_MHz'] for s in slow) if slow else None,
        'mem_clock_MHz_median': statistics.median(s['mem_clock_MHz'] for s in slow) if slow else None,
        'temperature_C_first_last_max': [slow[0]['temperature_C'], slow[-1]['temperature_C'],
                                         max(s['temperature_C'] for s in slow)] if slow else None,
        'utilization_gpu_pct_mean': statistics.fmean(s['utilization_gpu_pct'] for s in slow) if slow else None,
        'pstates': sorted({s['pstate'] for s in slow}),
        'nvml_backend': samples.get('backend'), 'nvml_process_query_supported': nvml_process_query,
        'foreign_pids_nvml': nvml_foreign, 'foreign_pids_nvidia_smi': smi_foreign,
        'gates': gates, 'valid': all(gates.values()),
    }
    flag = protocol.get('flag_counter_vs_sampled_rel_diff')
    value['flags'] = [] if value['counter_vs_sampled_rel_diff'] is None or flag is None or \
        value['counter_vs_sampled_rel_diff'] <= flag else ['counter and integrated sampled power differ by more than '
                                                           f'{100 * flag:.0f}%']
    return value


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'sample':
        sample_main(sys.argv[2:])
    else:
        raise SystemExit('usage: nvml_energy.py sample --uuid GPU-... --out F --stop F --ready F')
