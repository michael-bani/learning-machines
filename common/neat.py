"""NEAT: genomes, mutation, crossover and species."""
import math
import random

SIZE, SURVIVE, MUTATE_WEIGHTS = 150, 0.3, 0.8
ADD_CONNECTION, ADD_NODE, STAGNATION, SPECIES = 0.08, 0.04, 15, 8


class Genome:
    def __init__(self, conns, order):
        self.conns = conns  # [from, to, weight, enabled, innovation]
        self.order = order  # hidden and output nodes in evaluation order
        self.fitness = 0
        self.plan = None

    def copy(self):
        return Genome([c[:] for c in self.conns], self.order[:])

    def activate(self, inputs, n_outputs):
        if self.plan is None:
            self.plan = [(n, [(c[0], c[2]) for c in self.conns if c[3] and c[1] == n])
                         for n in self.order]
        v = dict(enumerate(inputs))
        n_inputs = len(inputs)
        v[n_inputs] = 1  # bias
        for node, incoming in self.plan:
            v[node] = math.tanh(sum(v.get(i, 0) * w for i, w in incoming))
        return [v[n_inputs + 1 + i] for i in range(n_outputs)]


def random_weight():
    return random.random() * 4 - 2


class Population:
    def __init__(self, n_inputs, n_outputs):
        self.n_inputs = n_inputs
        self.first_hidden = n_inputs + 1 + n_outputs
        self.next_node = self.first_hidden
        self.innovations, self.splits = {}, {}
        self.species, self.threshold = [], 1.5
        outputs = list(range(n_inputs + 1, self.first_hidden))
        self.genomes = [
            Genome([[i, o, random_weight(), True, self.innovation(i, o)]
                    for i in range(n_inputs + 1) for o in outputs], outputs[:])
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
        sources = list(range(self.n_inputs + 1)) + g.order
        for _ in range(20):
            source, target = random.choice(sources), random.choice(g.order)
            a = g.order.index(source) if source in g.order else -1
            if a >= 0 and a >= g.order.index(target):  # keep it feed-forward
                continue
            if self.n_inputs < source < self.first_hidden:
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
