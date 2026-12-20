"""Single-owner sensor updates, with a stable view for the Pygame main thread."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import time


def snapshot(sim):
    # The simulator publishes a new out / history / belief each scan. Scene edits
    # are serialized between jobs. Copy mutable containers read by the dashboard.
    view = copy(sim)
    view.csi = sim.csi.copy()
    view.fusion = copy(sim.fusion)
    if sim.fusion.csi is not None:
        view.fusion.csi = sim.fusion.csi.copy()
    view.slam = copy(sim.slam)
    view.slam.trajectory = sim.slam.trajectory[-800:]
    # Store the exact scan image, never query live log odds during rendering.
    gray = sim.slam.raw_map()
    view.slam.raw_map = lambda: gray
    view.route = copy(sim.route)
    assistant = sim.walk_assist
    if assistant is not None:
        view.walk_assist = copy(assistant)
        compare = getattr(assistant, 'compare', None)
        if compare is not None:
            view.walk_assist.compare = c = copy(compare)
            c.stops = list(compare.stops)
            c.outputs = compare.outputs.copy()
    return view


def advance(sim, dt):
    start = time.perf_counter()
    before = sim.t
    sim.step(dt)
    view = snapshot(sim)
    return view, sim.t-before, time.perf_counter()-start


class ScanPipeline:
    """One outstanding step, no queue of stale scans and no concurrent writes."""
    def __init__(self, sim):
        self.sim = sim
        self.view = snapshot(sim)
        self.job = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rx-inference')

    def submit(self, dt):
        assert self.job is None
        self.job = self.pool.submit(advance, self.sim, dt)

    def collect(self):
        future, self.job = self.job, None
        self.view, elapsed, busy = future.result()
        return elapsed, busy

    def close(self):
        self.pool.shutdown(wait=True)
        if self.job is not None:
            self.collect()
