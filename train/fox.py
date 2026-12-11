"""Fox run, NEAT. 6 inputs, 2 outputs, topology evolves."""
import argparse
import json
import math
import random
import re
from pathlib import Path

W, FX, NI, NO = 720, 70, 6, 2
SLIDE, CROUCH_COST, LIMIT = 24, 0.2, 20_000
SIZE, SURVIVE, MUTATE_WEIGHTS = 150, 0.3, 0.8
ADD_CONNECTION, ADD_NODE, STAGNATION, SPECIES = 0.08, 0.04, 15, 8
KINDS = {"log": (34, 0, 22), "rock": (26, 0, 46), "wall": (46, 28, 1000)}  # width, bottom, top


class Course:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.speed, self.t, self.next, self.obstacles = 6.0, 0, 420.0, []

    def step(self):
        self.t += 1
        self.speed = min(13, 6 + self.t / 600)
        for o in self.obstacles:
            o[0] -= self.speed
        while self.obstacles and self.obstacles[0][0] < -60:
            self.obstacles.pop(0)
        self.next -= self.speed
        if self.next <= 0:
            r = self.rng.random()
            kind = "log" if r < 0.4 else "rock" if r < 0.7 else "wall"
            self.obstacles.append([W, *KINDS[kind]])
            self.next = self.speed * 42 + self.rng.random() * 260


class Fox:
    def __init__(self):
        self.y, self.vy, self.dead, self.held = 0.0, 0.0, False, False
        self.score, self.crouched, self.slide = 0, 0, 0

    @property
    def fitness(self):
        return self.score - CROUCH_COST * self.crouched

    def sense(self, course):
        o = next((o for o in course.obstacles if o[0] + o[1] > FX - 18), None)
        if o is None:
            return 3, 0, 0, 0, course.speed / 13, self.y / 100
        x, width, bottom, top = o
        return ((x - FX) / (course.speed * 30), min(top, 60) / 60, bottom / 28, width / 40,
                course.speed / 13, self.y / 100)

    def step(self, course, jump, slide):
        if jump and self.y == 0:
            self.vy = 11.5
        if slide and not self.held and self.y == 0:
            self.slide = SLIDE
        self.held = slide
        low = self.slide > 0 and self.y == 0
        if self.slide > 0:
            self.slide -= 1
            self.crouched += 1
        if slide and self.y > 0:
            self.vy -= 1.2
        self.y += self.vy
        self.vy -= 0.65
        if self.y <= 0:
            self.y, self.vy = 0.0, 0.0
        height = 22 if low else 40
        for x, width, bottom, top in course.obstacles:
            if x < FX + 16 and x + width > FX - 16 and self.y < top and self.y + height > bottom:
                self.dead = True
        if not self.dead:
            self.score += 1


class Genome:
    def __init__(self, conns, order):
        self.conns = conns  # [from, to, weight, enabled, innovation]
        self.order = order  # hidden and output nodes in evaluation order
        self.fitness = 0
        self.plan = None

    def copy(self):
        return Genome([c[:] for c in self.conns], self.order[:])

    def activate(self, inputs):
        if self.plan is None:
            self.plan = [(n, [(c[0], c[2]) for c in self.conns if c[3] and c[1] == n])
                         for n in self.order]
        v = dict(enumerate(inputs))
        v[NI] = 1  # bias
        for node, incoming in self.plan:
            v[node] = math.tanh(sum(v.get(i, 0) * w for i, w in incoming))
        return v[NI + 1], v[NI + 2]


def random_weight():
    return random.random() * 4 - 2


class Population:
    first_hidden = NI + 1 + NO

    def __init__(self):
        self.next_node = self.first_hidden
        self.innovations, self.splits = {}, {}
        self.species, self.threshold = [], 1.5
        outputs = list(range(NI + 1, self.first_hidden))
        self.genomes = [
            Genome([[i, o, random_weight(), True, self.innovation(i, o)]
                    for i in range(NI + 1) for o in outputs], outputs[:])
            for _ in range(SIZE)
        ]

    def innovation(self, source, target):
        return self.innovations.setdefault((source, target), len(self.innovations))

    def mutate(self, g):
        if random.random() < MUTATE_WEIGHTS:
            for c in g.conns:
                if random.random() < 0.1:
                    c[2] = random_weight()
                else:
                    c[2] += (random.random() * 2 - 1) * 0.4
        if random.random() < ADD_CONNECTION:
            self.add_connection(g)
        if random.random() < ADD_NODE:
            self.add_node(g)
        g.plan = None
        return g

    def add_connection(self, g):
        sources = list(range(NI + 1)) + g.order
        for _ in range(20):
            source, target = random.choice(sources), random.choice(g.order)
            a = g.order.index(source) if source in g.order else -1
            if a >= 0 and a >= g.order.index(target):  # keep it feed-forward
                continue
            if NI < source < self.first_hidden:
                continue
            if any(c[0] == source and c[1] == target for c in g.conns):
                continue
            g.conns.append([source, target, random_weight(), True, self.innovation(source, target)])
            return

    def add_node(self, g):
        enabled = [c for c in g.conns if c[3]]
        if not enabled:
            return
        old = random.choice(enabled)
        source, target, weight, _, key = old
        if key not in self.splits:
            self.splits[key] = self.next_node
            self.next_node += 1
        node = self.splits[key]
        if node in g.order:
            return
        old[3] = False
        g.conns.append([source, node, 1, True, self.innovation(source, node)])
        g.conns.append([node, target, weight, True, self.innovation(node, target)])
        g.order.insert(g.order.index(target), node)

    def cross(self, a, b):
        if b.fitness > a.fitness:
            a, b = b, a
        other = {c[4]: c for c in b.conns}
        child = a.copy()
        for c in child.conns:
            if c[4] in other and random.random() < 0.5:
                c[2] = other[c[4]][2]
        return child

    def distance(self, a, b):
        other = {c[4]: c for c in b.conns}
        shared = [abs(c[2] - other[c[4]][2]) for c in a.conns if c[4] in other]
        apart = len(a.conns) + len(b.conns) - 2 * len(shared)
        weights = sum(shared) / len(shared) * 0.6 if shared else 0
        return apart / max(1, len(a.conns), len(b.conns)) * 4 + weights

    def evolve(self):
        for s in self.species:
            s["members"] = []
        for g in self.genomes:
            for s in self.species:
                if self.distance(g, s["leader"]) < self.threshold:
                    break
            else:
                s = {"leader": g, "members": [], "best": 0, "stale": 0}
                self.species.append(s)
            s["members"].append(g)
        self.species = [s for s in self.species if s["members"]]
        change = 0.15 if len(self.species) > SPECIES else -0.15
        self.threshold = max(0.3, self.threshold + change)

        for s in self.species:
            s["members"].sort(key=lambda g: -g.fitness)
            s["leader"] = s["members"][0]
            if s["leader"].fitness > s["best"]:
                s["best"], s["stale"] = s["leader"].fitness, 0
            else:
                s["stale"] += 1
        self.species.sort(key=lambda s: -s["leader"].fitness)
        self.species = [s for i, s in enumerate(self.species) if i == 0 or s["stale"] < STAGNATION]

        # fitness sharing: offspring follow the species average, not its size
        mean = [sum(g.fitness for g in s["members"]) / len(s["members"]) for s in self.species]
        total = sum(mean) or 1
        children = [self.species[0]["leader"].copy()]
        for s, m in zip(self.species, mean):
            pool = s["members"][: max(1, math.ceil(len(s["members"]) * SURVIVE))]
            for k in range(int(m / total * SIZE + 0.5)):
                if len(children) == SIZE:
                    break
                if k == 0 and len(s["members"]) > 4:
                    children.append(s["leader"].copy())
                else:
                    child = self.cross(random.choice(pool), random.choice(pool))
                    children.append(self.mutate(child))
        while len(children) < SIZE:
            children.append(self.mutate(self.species[0]["leader"].copy()))
        self.genomes = children


def run(genomes, seed):
    """All foxes on the same course until the last one falls."""
    course = Course(seed)
    foxes = [Fox() for _ in genomes]
    alive = list(zip(genomes, foxes))
    while alive and course.t < LIMIT:
        course.step()
        for g, fox in alive:
            jump, slide = g.activate(fox.sense(course))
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
    population = Population()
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
