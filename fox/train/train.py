"""Fox run, NEAT. 6 inputs, 2 outputs, topology evolves."""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

from env import LIMIT, Course, Fox
from neat import Genome, Population


def run(genomes, seed):
    """All foxes on the same course until the last one falls."""
    course = Course(seed)
    foxes = [Fox() for _ in genomes]
    alive = list(zip(genomes, foxes))
    while alive and course.t < LIMIT:
        course.step()
        for g, fox in alive:
            jump, slide = g.activate(fox.sense(course), 2)
            fox.step(course, jump > 0, slide > 0 and jump <= 0)
        alive = [(g, fox) for g, fox in alive if not fox.dead]
    return foxes


def evaluate(genome, courses):
    scores = [run([genome], 1000 + i)[0].score for i in range(courses)]
    return sum(scores) / courses


def load(path):
    data = json.loads(re.search(r"BRAIN=(\{.*\});", Path(path).read_text()).group(1))
    return Genome([[a, b, w, True, 0] for a, b, w in data["conns"]], data["order"])


def save(path, genome):
    data = {"order": genome.order,
            "conns": [[c[0], c[1], round(c[2], 4)] for c in genome.conns if c[3]]}
    Path(path).write_text(f"const BRAIN={json.dumps(data, separators=(',', ':'))};\n")


def train(generations):
    population = Population(n_inputs=6, n_outputs=2)
    champion, record = None, 0
    for n in range(1, generations + 1):
        foxes = run(population.genomes, random.randrange(10**9))
        for g, fox in zip(population.genomes, foxes):
            g.fitness = fox.fitness
        leader = max(population.genomes, key=lambda g: g.fitness)
        best = max(fox.score for fox in foxes)
        if best >= record:
            record, champion = best, leader.copy()
        print(f"generation {n}  best {best}  species {len(population.species) or 1}", flush=True)
        if best >= LIMIT and evaluate(leader, 10) > 0.95 * LIMIT:
            return leader
        population.evolve()
    return champion


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generations", type=int, default=60)
    p.add_argument("--eval", metavar="BRAIN_JS", help="only evaluate saved weights")
    p.add_argument("--out", metavar="BRAIN_JS", help="write the champion")
    args = p.parse_args()

    champion = load(args.eval) if args.eval else train(args.generations)
    print(f"20 unseen courses: mean score {evaluate(champion, 20):.0f} of {LIMIT}")
    if args.out:
        save(args.out, champion)


if __name__ == "__main__":
    main()
