"""Course and fox physics. Same as main.js."""
import random

W, FX = 720, 70
SLIDE, CROUCH_COST, LIMIT = 24, 0.2, 20_000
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
