"""Growing creature, NEAT on two networks: one grows the body, one drives the muscles."""
import argparse
import json
import math
import re
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

from env import LAST_STAGE, MAX_NODES, fitness, stage_goal
from neat import Genome, Population


class Pair:
    def __init__(self, body, brain):
        self.body, self.brain, self.fitness = body, brain, 0.0

    def copy(self):
        return Pair(self.body.copy(), self.brain.copy())


class Evolution(Population):
    def __init__(self):
        super().__init__(1, 1)
        self.bodies, self.brains = Population(4, 3), Population(8, 1)
        # start as a single ball: growing has to be discovered
        for g in self.bodies.genomes:
            for c in g.conns:
                c[2] *= 0.5
                if c[0] == 4 and c[1] == 5:
                    c[2] = -1
        self.genomes = [Pair(a, b) for a, b in zip(self.bodies.genomes, self.brains.genomes)]

    def mutate(self, g):
        self.bodies.mutate(g.body)
        self.brains.mutate(g.brain)
        return g

    def cross(self, a, b):
        if b.fitness > a.fitness:
            a, b = b, a
        a.body.fitness = a.brain.fitness = 1
        b.body.fitness = b.brain.fitness = 0
        return Pair(self.bodies.cross(a.body, b.body), self.brains.cross(a.brain, b.brain))

    def distance(self, a, b):
        return (self.bodies.distance(a.body, b.body) + self.brains.distance(a.brain, b.brain)) / 2


def size_at(generation):
    """The largest allowed body grows over the generations."""
    return min(MAX_NODES, 3 + generation // 3)


def score(job):
    value, reach = fitness(*job)
    return (value, reach) if math.isfinite(value) else (0.0, 0.0)


def pack(pair):
    return [{"o": g.order, "c": [[c[0], c[1], c[2]] for c in g.conns if c[3]]}
            for g in (pair.body, pair.brain)]


def unpack(data):
    return Pair(*[Genome([[a, b, w, True, 0] for a, b, w in g["c"]], g["o"]) for g in data])


def load(path):
    return json.loads(re.search(r"BRAIN=(\[.*\]);", Path(path).read_text()).group(1))


def train(generations, workers):
    evolution = Evolution()
    history = [{"gen": 1, "max": size_at(1), "stage": 0, "score": 0, "net": pack(evolution.genomes[0])}]
    stage, record = 0, 0
    with Pool(workers) as pool:
        for generation in range(1, generations + 1):
            size = size_at(generation)
            jobs = [(g.body, g.brain, size, stage) for g in evolution.genomes]
            reach = 0.0
            for genome, (value, far) in zip(evolution.genomes, pool.map(score, jobs)):
                genome.fitness = value
                reach = max(reach, far)
            best = max(evolution.genomes, key=lambda g: g.fitness)
            # keep the ancestors that were a clear step forward
            if best.fitness > record * 1.08 + 15:
                record = best.fitness
                history.append({"gen": generation, "max": size, "stage": stage,
                                "score": int(best.fitness + 0.5), "net": pack(best)})
            # crossed the first pit: make the pits wider
            if stage < LAST_STAGE and reach > stage_goal(stage):
                stage, record = stage + 1, 0
                print(f"generation {generation}  pits widen: stage {stage}", flush=True)
            if generation % 10 == 0:
                print(f"generation {generation}  best {best.fitness:.0f}  "
                      f"stage {stage}  record {history[-1]['score']}", flush=True)
            evolution.evolve()
    return history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generations", type=int, default=250)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--eval", metavar="BRAIN_JS", help="only evaluate saved creatures")
    p.add_argument("--out", metavar="BRAIN_JS", help="write the ancestors of the best creature")
    args = p.parse_args()

    history = load(args.eval) if args.eval else train(args.generations, args.workers)
    for entry in history:
        pair = unpack(entry["net"])
        value = score((pair.body, pair.brain, entry["max"], entry.get("stage", LAST_STAGE)))[0]
        print(f"generation {entry['gen']}  saved {entry['score']}  replayed {value:.0f}")
    if args.out:
        data = json.dumps(history, separators=(",", ":"))
        Path(args.out).write_text(f"const BRAIN={data};\n")


if __name__ == "__main__":
    main()
