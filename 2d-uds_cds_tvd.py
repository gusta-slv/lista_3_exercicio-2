import numpy as np

## Dados do problema
gama = 0.0
N_x = 100
N_y = 100
L_x = 1.0
L_y = 1.0

dx = L_x/N_x
dy = L_y/N_y

## Dados assumidos
rho = 1.0
#cp = 1.0
u = v = 1.0

## Inputs pessoais para o problema
dt = 0.1

t = 0.0
n = 0
#Limite para verificar se atingiu o equilíbrio no volume de controle
TOL = 1.0e-6
max_iter = 100
N_steps = 10000
# Limite para verificar se atingiu o regime permanente
TOL_t = 1.0e-5
lista_phi_t = []
lista_t = []

## Criação de vetores
x_values = np.linspace(dx/2, L_x - dx/2, N_x) ## Vetor posição X dos centros dos V.C.
y_values = np.linspace(dy/2, L_y - dy/2, N_y) ## Vetor posição Y dos centros dos V.C.
phi_values = np.zeros((N_x, N_y)) ## Vetor da variável da iteração atual para cada V.C. (inicialmente zero)
phi_values_old = phi_values.copy() ## Vetor de variável do t anterior para cada V.C.(inicialmente zero)
phi_values_iter = phi_values.copy() ## Vetor de variável da iteração anterior para cada V.C.(inicalmente zero)
RESIDUAL_values = np.zeros_like(phi_values) ## Vetor de resíduo para cada V.C.

## Definições da dinâmica do problema
transiente = True ## Define se será avaliado o problema com transiente (True) ou no regime permanente (False)
metodo = "tdma"
esquema = "tvd-vanleer"

## Criar ferramentas para visualizar os casos
hist_res=[]

## Condiçoes de contorno
phi_CC_left = 1.0
phi_CC_bot = 2.0

## Avaliando o resíduo
AP_arr = np.zeros((N_x,N_y))
AW_arr = np.zeros((N_x,N_y))
AE_arr = np.zeros((N_x,N_y))
AN_arr = np.zeros((N_x,N_y))
AS_arr = np.zeros((N_x,N_y))
BP_arr = np.zeros((N_x,N_y))

variacao = 999999.0
while (variacao > TOL_t) and (n < N_steps): ## Avançar no tempo até regime permanente
    k_iter = 0
    RESIDUAL = 999999.0
    phi_values_iter = phi_values_old.copy()
    while (RESIDUAL > TOL) and k_iter < max_iter: ## Fazer as iterações até convergir ou até o limite
        for j in range(N_y):
            Am = np.zeros(N_x)
            Bm = np.zeros(N_x)
            Cm = np.zeros(N_x)
            Dm = np.zeros(N_x)
            Pm = np.zeros(N_x)
            Qm = np.zeros(N_x)
            for i in range(N_x): ## Varrer todos os V.C
                M_P = rho * dx * dy
                M_P_0 = rho * dx * dy #Considerando rho constante

                if transiente == True:
                    A_P_0 = M_P_0/dt
                    A_P_T = M_P/dt
                else:
                    A_P_0 = 0.0
                    A_P_T = 0.0

                if i == 0: ## CC. esquerda
                    A_e = gama * dy/dx
                    A_n = gama * dx/dy
                    A_s = rho * v * dx + gama * dx/dy
                    A_w = 0.0
                    B_P = A_P_0 * phi_values_old[i , j] + (((2 * gama * dy/dx) + rho * u * dy)* phi_CC_left)
                    A_P = A_P_T + A_e + A_w + A_n + A_s + (2 * gama * dy/dx) + rho * u * dy

                    phi_W = 0.0
                    phi_E = phi_values_iter[i+1 , j]

                    if j == 0: ## CC. canto esquerdo inferior
                        A_s = 0.0
                        phi_S = 0.0
                        B_P = A_P_0 * phi_values_old[i , j] + (((2 * gama * dx/dy) + rho * v * dx)* phi_CC_bot) + (((2 * gama * dy/dx) + rho * u * dy)* phi_CC_left)
                        A_P = A_P_T + A_e + A_w + A_n + A_s + ((2 * gama * dx/dy) + rho * v * dx) + ((2 * gama * dy/dx) + rho * u * dy)
                    else:
                        phi_S = phi_values[i , j-1]
                    if j == (N_y-1): ## CC. canto esquerdo superior
                        A_n = 0.0
                        phi_N = 0.0
                        A_P = A_P_T + A_e + A_w + A_n + A_s + ((2 * gama * dy/dx) + rho * u * dy)
                    else:
                        phi_N = phi_values_iter[i , j+1]
                    
                    # Gauss: phi_values[i , j] = (A_w * phi_W + A_e * phi_E + A_n * phi_N + A_s * phi_S + B_P) / A_P

                elif i == (N_x-1): ## CC. direita
                    A_w = rho * u * dy + gama * dy/dx
                    A_n = gama * dx/dy
                    A_s = rho * v * dx + gama * dx/dy
                    A_e = 0.0
                    B_P = A_P_0 * phi_values_old[i,j]
                    A_P = A_P_T + A_e + A_w + A_n + A_s

                    phi_W = phi_values[i-1 , j]
                    phi_E = 0.0

                    if j == 0: ## CC canto direito inferior
                        A_s = 0.0
                        phi_S = 0.0
                        B_P = A_P_0 * phi_values_old[i , j] + (((2 * gama * dx/dy) + rho * v * dx) * phi_CC_bot)
                        A_P = A_P_T + A_e + A_w + A_n + A_s + (2 * gama * dx/dy) + rho * v * dx
                    else:
                        phi_S = phi_values[i , j-1]
                    if j == (N_y-1): ## CC. canto direito superior
                        A_n = 0.0
                        phi_N = 0.0
                        A_P = A_P_T + A_e + A_w + A_n + A_s
                    else:
                        phi_N = phi_values_iter[i , j+1]

                    # Gauss: phi_values[i , j] = (A_w * phi_W + A_e * phi_E + A_n * phi_N + A_s * phi_S+ B_P) / A_P
                
                else: ## Volumes internos
                    A_e = gama * dy/dx
                    A_w = gama * dy/dx + rho * u * dy
                    A_n = gama * dx/dy
                    A_s = gama * dx/dy + rho * v * dx
                    B_P = A_P_0 * phi_values_old[i , j]
                    A_P = A_P_T + A_e + A_w + A_n + A_s

                    phi_W = phi_values[i - 1 , j]
                    phi_E = phi_values_iter[i + 1, j]

                    if j == 0: ##CC inferior
                        A_s = 0.0
                        phi_S = 0.0
                        B_P = A_P_0 * phi_values_old[i , j] + (((rho * v * dx) + (2 * gama * dx/dy)) * phi_CC_bot)
                        A_P = A_P_T + A_e + A_w + A_n + A_s + (rho * v * dx) + (2 * gama * dx/dy)
                    else:
                        phi_S = phi_values[i , j-1]

                    if j == N_y-1: 
                        A_n = 0.0
                        phi_N = 0.0
                        A_P = A_P_T + A_e + A_w + A_n + A_s
                    else:
                        phi_N = phi_values_iter[i , j+1]
                    
                    # Gauss: phi_values[i , j] = (A_w * phi_W + A_e * phi_E + A_n * phi_N + A_s * phi_S + B_P) / A_P

                ## Correção adiada: diferença CDS - UDS nas faces internas (com phi da iteração anterior)
                if esquema == "cds":
                    phi_P_it = phi_values_iter[i , j]
                    corr = 0.0
                    if i < N_x-1:   ## face leste
                        corr = corr + rho * u * dy * (phi_values_iter[i+1 , j] - phi_P_it)/2
                    if i > 0:       ## face oeste
                        corr = corr - rho * u * dy * (phi_P_it - phi_values_iter[i-1 , j])/2
                    if j < N_y-1:   ## face norte
                        corr = corr + rho * v * dx * (phi_values_iter[i , j+1] - phi_P_it)/2
                    if j > 0:       ## face sul
                        corr = corr - rho * v * dx * (phi_P_it - phi_values_iter[i , j-1])/2
                    B_P = B_P - corr

                if esquema == "tvd-vanleer":
                    corr = 0.0
                    if i < N_x-1:   ## face leste
                        if abs(phi_values_iter[i+1,j]-phi_values_iter[i,j]) > 1.0e-12:
                            if i > 0:
                                r = ((phi_values_iter[i , j]- phi_values_iter[i -1 , j])/(phi_values_iter[i+1 , j] - phi_values_iter[i , j]))
                            else:
                                r = ((phi_values_iter[i , j] - phi_CC_left)/(phi_values_iter[i+1 , j] - phi_values_iter[i , j]))
                            csi = (r + np.abs(r))/(1 + np.abs(r))
                        else:
                            csi = 0.0
                        phi_f = phi_values_iter[i , j] + csi*0.5*(phi_values_iter[i+1,j] - phi_values_iter[i , j])
                        corr = corr + rho * u * dy * (phi_f - phi_values_iter[i,j])
                    if i > 0:       ## face oeste
                        if abs(phi_values_iter[i,j]-phi_values_iter[i-1,j]) > 1.0e-12:
                            if i > 1:
                                r = ((phi_values_iter[i -1, j]- phi_values_iter[i - 2 , j])/(phi_values_iter[i , j] - phi_values_iter[i - 1, j]))
                            else:
                                r = ((phi_values_iter[i -1, j]- phi_CC_left)/(phi_values_iter[i , j] - phi_values_iter[i - 1, j]))
                            csi = (r + np.abs(r))/(1 + np.abs(r))
                        else:
                            csi=0.0
                        phi_f = phi_values_iter[i - 1 , j] + csi * 0.5 * (phi_values_iter[i,j] - phi_values_iter[i - 1, j])
                        corr = corr - rho * u * dy * (phi_f - phi_values_iter[i-1 , j])
   
                    if j < N_y-1:   ## face norte
                        if abs(phi_values_iter[i,j+1]-phi_values_iter[i,j]) > 1.0e-12:
                            if j > 0:
                                r = ((phi_values_iter[i , j]- phi_values_iter[i , j-1])/(phi_values_iter[i , j+1] - phi_values_iter[i , j]))
                            else:
                                r = ((phi_values_iter[i , j] - phi_CC_bot)/(phi_values_iter[i , j+1] - phi_values_iter[i , j]))
                            csi = (r + np.abs(r))/(1 + np.abs(r))
                        else:
                            csi = 0.0
                        phi_f = phi_values_iter[i , j] + csi*0.5*(phi_values_iter[i,j+1] - phi_values_iter[i , j])
                        corr = corr + rho * v * dx * (phi_f - phi_values_iter[i,j])
                    if j > 0:       ## face sul de P (interna): U = SS, C = S, D = P
                        if abs(phi_values_iter[i,j]-phi_values_iter[i,j-1]) > 1.0e-12:
                            if j > 1:
                                r = ((phi_values_iter[i , j-1]- phi_values_iter[i , j-2])/(phi_values_iter[i , j] - phi_values_iter[i , j-1]))
                            else:
                                r = ((phi_values_iter[i , j-1]- phi_CC_bot)/(phi_values_iter[i , j] - phi_values_iter[i , j-1]))
                            csi = (r + np.abs(r))/(1 + np.abs(r))
                        else:
                            csi=0.0
                        phi_f = phi_values_iter[i , j-1] + csi * 0.5 * (phi_values_iter[i,j] - phi_values_iter[i , j-1])
                        corr = corr - rho * v * dx * (phi_f - phi_values_iter[i , j-1])
                        
                    B_P = B_P - corr

                AP_arr[i , j] = A_P
                AW_arr[i , j] = A_w
                AE_arr[i , j] = A_e
                AN_arr[i , j] = A_n
                AS_arr[i , j] = A_s
                BP_arr[i , j] = B_P

            #TDMA
                Am[i] = A_P
                Bm[i] = -A_e
                Cm[i] = -A_w
                Dm[i] = A_n * phi_N + A_s * phi_S + B_P
                if i == 0:
                    Qm[i] =Dm[i]/Am[i]
                    Pm[i] = -Bm[i]/Am[i]
                else:
                    Qm[i] = (Dm[i] - Cm[i]*Qm[i-1])/(Am[i]+ Cm[i]*Pm[i-1])
                    Pm[i] = -Bm[i]/(Am[i] +  Cm[i]*Pm[i-1])
            for ii in range(N_x):
                pos = N_x - 1 - ii
                if pos == N_x - 1:
                    phi_values[pos , j] = Qm[pos]
                else:                 
                    phi_values[pos , j] = Pm[pos] * phi_values[pos + 1, j] + Qm[pos]                
        #Calculando o resíduo em cada VC
        for j in range(N_y):
            for i in range(N_x):
                # Para todos os VC. temos BP e AP, porém nos volumes extremos em cada direção, pode não haver AW, AW, AN e AS.
                RES = BP_arr[i , j] - AP_arr[i , j] * phi_values[i , j] 
                if i > 0:
                    RES = RES + AW_arr[i , j] * phi_values[i-1 , j]
                if i < (N_x -1):
                    RES = RES + AE_arr[i , j] * phi_values[i+1, j]
                if j > 0:
                    RES = RES + AS_arr[i , j] * phi_values[i, j-1]
                if j < (N_y-1):
                    RES = RES + AN_arr[i, j] * phi_values[i, j+1]
                RESIDUAL_values[i,j] = np.abs(RES)
        #Encontrando o valor máximo de reíduo dentre todos os VC
        RESIDUAL = np.max(RESIDUAL_values)
        phi_values_iter = phi_values.copy()
        hist_res.append(RESIDUAL)
        k_iter+=1
    if RESIDUAL > TOL:
        print(f"Passo {n+1}: limite de iterações atingido, resíduo = {RESIDUAL: .3}")
    
    # Agora verificando se atingiu regime permanente
    t = t + dt
    lista_phi_t.append(phi_values.copy())
    lista_t.append(t)

    variacao = np.max(np.abs(phi_values - phi_values_old))
    phi_values_old = phi_values.copy()
    n = n + 1
    print(f"passo {n}, t = {t:.2f}, variação = {variacao:.2e}")
if variacao <= TOL_t:
    print(f"Regime permanente em {n} passos, t = {t:.3f}")
else:
    print(f"Limite de passos atingido")

tempos = np.array(lista_t)

for ts in [0.1, 0.5, 1.0]:
    k = int(np.argmin(np.abs(tempos - ts)))
    np.savetxt(f"resultados/phi_{esquema}_N{N_x}_t{ts:.1f}.txt", lista_phi_t[k], header=f"t={lista_t[k]:.4f} s | linhas i (x) colunas> j (y)")
np. savetxt(f"resultados/phi_{esquema}_N{N_x}_permanente.txt", phi_values, header=f"t = {t:.4f} s (regime permanente) | linhas i(x) , colunas: j(y)")

#np.savetxt(f"resultados/hist_{metodo}.txt", hist_res)
a=1 ## Apenas uma linha para permitir o debug