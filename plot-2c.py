import numpy as np
import matplotlib.pyplot as plt

esquema = "tvd-vanleer"

## 1) Evolução no tempo ao longo da diagonal y = x (para cada malha)
for N in [10, 50, 100]:
    plt.figure()
    i = np.arange(N)
    x = (i + 0.5)/N
    for inst in ["t0.1", "t0.5", "t1.0", "permanente"]:
        phi = np.loadtxt(f"resultados/phi_{esquema}_N{N}_{inst}.txt")
        plt.plot(x, phi[i, i], '-', label=inst)
    plt.plot([0, 1], [1.5, 1.5], 'k--', label="Exata (regime permanente)")
    plt.xlabel("x ao longo da diagonal y = x")
    plt.ylabel("fi")
    plt.title(f"{esquema.upper()}, {N}x{N}")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"resultados/{esquema}_diag_tempo_N{N}.png", dpi=150)
    plt.show()

## 2) Comparação entre malhas em t = 0.5 ao longo de y = x
plt.figure()
for N in [10, 50, 100]:
    i = np.arange(N)
    x = (i + 0.5)/N
    phi = np.loadtxt(f"resultados/phi_{esquema}_N{N}_t0.5.txt")
    plt.plot(x, phi[i, i], '-o', markersize=3, label=f"{N}x{N}")
plt.plot([0, 0.5, 0.5, 1], [1.5, 1.5, 0, 0], 'k--', label="Exata (t = 0.5)")
plt.xlabel("x ao longo da diagonal y = x")
plt.ylabel("fi")
plt.title(f"{esquema.upper()}, t = 0.5")
plt.legend()
plt.grid(True)
plt.savefig(f"resultados/{esquema}_diag_malhas_t05.png", dpi=150)
plt.show()

## 3) Mapa de cor do regime permanente
plt.figure()
N = 50
phi = np.loadtxt(f"resultados/phi_{esquema}_N{N}_permanente.txt")
faces = np.linspace(0, 1, N + 1)
plt.pcolormesh(faces, faces, phi.T, cmap="Blues", vmin=1.0, vmax=2.0)   # .T: linhas = y
plt.colorbar(label="fi")
plt.plot([0, 1], [0, 1], 'k--')          # diagonal y = x
plt.xlabel("x")
plt.ylabel("y")
plt.gca().set_aspect("equal")
plt.savefig(f"resultados/{esquema}_mapa_N{N}.png", dpi=150)
plt.show()

