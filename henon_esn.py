"""Однокрокове прогнозування відображення Енона. Залежність — NumPy."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Protocol:
    # Перший фрагмент є основним. Інші потрібні для перевірки чутливості.
    a: float = 1.4
    b: float = 0.3
    x0: float = 0.0
    y0: float = 0.0
    transient: int = 1000
    washout: int = 100
    train: int = 100
    test: int = 100
    nodes: int = 32
    radius: float = 0.9
    ridge: float = 1e-6
    runs: int = 30
    windows: int = 20
    noise_pct: tuple = (0, 1, 5, 10, 20)
    noise_seed: int = 10000

    @property
    def width(self):
        # Для N пар «вхід–ціль» необхідно N + 1 значень ряду.
        return self.washout + self.train + self.test + 1


def henon(p):
    """Повертає x і y разом з початковою точкою. Порядок операцій важливий."""
    n = p.transient + p.windows * p.width
    points = np.empty((n, 2), dtype=np.float64)
    x, y = p.x0, p.y0
    for i in range(n):
        points[i] = x, y
        # Окремі операції Python float, без округлення між ітераціями.
        x, y = 1.0 - p.a * (x * x) + y, p.b * x
    if not np.isfinite(points).all():
        raise ValueError("Траєкторія вийшла за межі числового діапазону.")
    return points


@dataclass(frozen=True)
class Window:
    start: int
    warm: np.ndarray
    train: np.ndarray
    train_target: np.ndarray
    test: np.ndarray
    test_target: np.ndarray

    @property
    def first_test_t(self):
        return self.start + len(self.warm) + len(self.train)


def split(series, p, index=0):
    """Вікна не перекриваються. Прогрів, навчання, тест ідуть за часом."""
    if not 0 <= index < p.windows or p.washout < 1:
        raise ValueError("Перевірте індекс вікна та довжину прогріву.")
    start = p.transient + index * p.width
    x = series[start:start + p.width]
    if len(x) != p.width:
        raise ValueError("Для цього вікна бракує точок.")
    i, j = p.washout, p.washout + p.train
    return Window(start, x[:i], x[i:j], x[i+1:j+1], x[j:-1], x[j+1:])


@dataclass(frozen=True)
class Readout:
    weights: np.ndarray
    intercept: float

    def __call__(self, features):
        return features @ self.weights + self.intercept


def fit(features, target, penalty=0.0):
    """МНК або ridge через доповнену матрицю. Вільний член без штрафу."""
    mean_x, mean_y = features.mean(axis=0), target.mean()
    x, y = features - mean_x, target - mean_y
    if penalty > 0:
        n = features.shape[1]
        x = np.vstack((x, np.sqrt(penalty) * np.eye(n)))
        y = np.r_[y, np.zeros(n)]
    weights = np.linalg.lstsq(x, y, rcond=None)[0]
    return Readout(weights, float(mean_y - mean_x @ weights))


@dataclass(frozen=True)
class Reservoir:
    win: np.ndarray
    w: np.ndarray
    bias: np.ndarray

    @classmethod
    def create(cls, p, seed):
        """Щільні матриці. Випадкові ваги та зсув із U[-1, 1)."""
        rng = np.random.Generator(np.random.PCG64(seed))
        win = rng.uniform(-1, 1, p.nodes)
        bias = rng.uniform(-1, 1, p.nodes)
        w = rng.uniform(-1, 1, (p.nodes, p.nodes))
        radius = np.max(np.abs(np.linalg.eigvals(w)))
        if radius == 0:
            raise ValueError("Нульовий спектральний радіус.")
        return cls(win, w * (p.radius / radius), bias)

    def states(self, inputs, initial=None):
        """Стан рядка i враховує входи до i включно й жодного пізнішого."""
        h = np.zeros(len(self.win)) if initial is None else initial.copy()
        result = np.empty((len(inputs), len(self.win)))
        for i, u in enumerate(inputs):
            h = np.tanh(self.win * u + self.w @ h + self.bias)
            result[i] = h
        return result

    def static(self, inputs):
        """Ті самі ознаки, але W=0, тож інформація з минулого не надходить."""
        return np.tanh(inputs[:, None] * self.win + self.bias)


def controls(x, previous):
    lag = np.r_[previous, x[:-1]]
    return {
        "linear": x[:, None],
        "lag": np.column_stack((x, lag)),
        # Цей контроль знає форму рівняння, але не його коефіцієнти.
        "quadratic": np.column_stack((x*x, lag)),
    }


class TrainedModels:
    """Навчання виконується лише на чистому навчальному відрізку."""
    def __init__(self, window, reservoir, p):
        self.reservoir = reservoir
        self.mu = window.train.mean()
        self.sigma = window.train.std(ddof=0)
        if self.sigma == 0:
            raise ValueError("Потрібен непостійний вхід.")
        self.last_input = window.train[-1]
        self.readouts = {
            key: fit(values, window.train_target)
            for key, values in controls(window.train, window.warm[-1]).items()
        }
        warm = (window.warm - self.mu) / self.sigma
        train = (window.train - self.mu) / self.sigma
        h0 = reservoir.states(warm)[-1]
        states = reservoir.states(train, h0)
        self.last_state = states[-1].copy()
        self.readouts["static"] = fit(reservoir.static(train), window.train_target, p.ridge)
        self.readouts["esn"] = fit(states, window.train_target, p.ridge)

    def predict(self, observed):
        """Кожен рівень шуму стартує з того самого кінцевого стану навчання."""
        inputs = (observed - self.mu) / self.sigma
        features = controls(observed, self.last_input)
        features["static"] = self.reservoir.static(inputs)
        features["esn"] = self.reservoir.states(inputs, self.last_state)
        return {key: self.readouts[key](values) for key, values in features.items()}


def metrics(actual, prediction):
    """R² відносно середнього тестових цілей та RMSE в одиницях x."""
    if actual.shape != prediction.shape or actual.ndim != 1:
        raise ValueError("Потрібні два однакові за довжиною вектори.")
    mse = np.mean((actual - prediction)**2)
    variance = np.var(actual)
    if variance == 0 or not np.isfinite(mse):
        raise ValueError("Неможливо оцінити прогноз.")
    return float(1 - mse / variance), float(np.sqrt(mse))
