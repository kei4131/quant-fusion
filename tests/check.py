import numpy as np
import pandas as pd
from engine import execute, stats

d = pd.DataFrame(dict(o=[100.0] * 40, c=[100.0] * 40, l=[98.0] * 40, h=[104.0] * 40))
a = np.ones(40)
orders, t = execute(d, a, [0, 1, 12])
assert orders == 2 and t[1][1] == 13
assert np.isclose(stats(d, orders, t, 40)["return_12"], (0.9988 / 1.0012) ** 2 - 1)
assert execute(d, a, [0], bracket=True)[1][0][-1] == "stop"
d.l = 99.5
assert execute(d, a, [0, 1, 2, 3], mode="pull") == (2, [])
