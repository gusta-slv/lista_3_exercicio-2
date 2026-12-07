import numpy as np

## Dados do problema
gama = 0.0
N_x = 10
N_y = 1

L_x = 1.0
dx = L_x/N_x
dy = 1.0

## Dados assumidos
rho = 1.0
#cp = 1.0
u_x = 1.0
u_y = 1.0

## Inputs pessoais para o problema
dt = 0.1
TOL = 1.0e-6
max_iter = 1000
N_steps = 1

L_y = N_y*dy

## Criação de vetores
x_values = np.linspace(dx/2, L_x - dx/2, N_x) ## Vetor posição X dos centros dos V.C.
y_values = np.linspace(dy/2, L_y - dy/2, N_y) ## Vetor posição Y dos centros dos V.C.
phi_values = np.zeros((N_x, N_y)) ## Vetor da variável da iteração atual para cada V.C. (inicialmente zero)
phi_values_old = phi_values.copy() ## Vetor de variável do t anterior para cada V.C.(inicialmente zero)
phi_values_iter = phi_values.copy() ## Vetor de variável da iteração anterior para cada V.C.(inicalmente zero)
RESIDUAL_values = phi_values.copy() ## Vetor de resíduo para cada V.C.

## Definições da dinâmica do problema
transiente = False ## Define se será avaliado o problema com transiente (True) ou no regime permanente (False)
metodo = "tdma"
interpol = "expo" #cds, uds, expo, 

## Avaliando o resíduo
AP_arr = np.zeros((N_x,N_y))
AW_arr = np.zeros((N_x,N_y))
AE_arr = np.zeros((N_x,N_y))
AN_arr = np.zeros((N_x,N_y))
AS_arr = np.zeros((N_x,N_y))
BP_arr = np.zeros((N_x,N_y))

## Condiçoes iniciais
phi_CC_left = 0.0
phi_CC_bot = 0.0
phi_CC_right = 1.0

for n in range(N_steps): ## Varrer para todos os instantes de tempo
    k_iter = 0
    RESIDUAL = 999999.0
    phi_values_iter = phi_values_old.copy()
    hist_res=[]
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
                    A_s = gama * dx/dy
                    A_w = 0.0
                    B_P = A_P_0 * phi_values_old[i , j] + ((2 * gama * dy/dx) * phi_CC_left)
                    A_P = A_P_T + A_e + A_w + A_n + A_s + (2 * gama * dy/dx)

                    phi_W = 0.0
                    phi_E = phi_values_iter[i+1 , j]

                    if j == 0: ##CC. canto esquerdo inferior
                        if u_x > 0.0:
                            if u_y > 0:
                                A_s = 0.0
                                A_P = A_P_T + rho * u_x + rho * u_y
                                B_P = A_P_0 + rho * u_x * phi_CC_left + rho * u_y * phi_CC_bot
                            else:
                                A_P = A_P_T + rho * u_x - rho * u_y
                                B_P = A_P_0 + rho * u_x * phi_CC_left
                                A_n = - rho * u_y
                        else:
                            if u_y > 0 :
                                A_P = A_P_T - rho * u_x + rho * u_y
                                A_e = - rho * u_x
                                B_P = A_P_0 + rho * u_y * phi_CC_bot
                            else:
                                A_P = A_P_T - rho * u_x - rho * u_y
                                A_e = - rho * u_x
                                A_n = rho * u_y

                    if j == (N_y-1): ##CC. canto esquerdo superior
                        if u_x > 0.0:
                            A_P = A_P_T + rho * u_x + rho * u_y - rho * u_y
                            B_P = A_P_0 + rho * u_x
                        else:
                            A_P = - rho * u_x + rho * u_y - rho * u_y
                            A_e = rho * u_x
                    else: ##CC. esquerda
                        if u_x > 0.0:
                            if u_y > 0:
                                A_s = 0.0
                                A_P = A_P_T + rho * u_x + rho * u_y
                                A_s = rho * u_y
                                B_P = A_P_0 + rho * u_x * phi_CC_left 
                            else:
                                A_P = A_P_T + rho * u_x - rho * u_y
                                B_P = A_P_0 + rho * u_x * phi_CC_left
                                A_n = - rho * u_y
                        else:
                            if u_y > 0 :
                                A_P = A_P_T - rho * u_x + rho * u_y
                                A_e = - rho * u_x
                                A_s = rho * u_y * phi_CC_bot
                                B_P = A_P_0
                            else:
                                A_P = A_P_T - rho * u_x - rho * u_y
                                A_e = - rho * u_x
                                A_n = rho * u_y           

                elif i == (N_x-1): ## CC. direita
                    A_w = gama * dy/dx
                    A_n = gama * dx/dy
                    A_s = gama * dx/dy
                    A_e = 0.0
                    B_P = A_P_0 * phi_values_old[i,j] + (2 * gama * dy/dx) * phi_CC_right
                    A_P = A_P_T + A_e + A_w + A_n + A_s + (2 * gama * dy/dx)

                    phi_W = phi_values[i-1 , j]
                    phi_E = phi_CC_right

                    if j == 0: ## CC. canto direito inferior
                        if u_y > 0:
                            A_P = rho * u_x - rho * u_x + rho * u_y
                            B_P = rho * u_y * phi_CC_bot
                        else:
                            A_P = rho * u_x - rho * u_x - rho * u_y
                            A_n = - rho * u_y
                    if j == (N_y-1):
                        A_P = rho * u_x - rho * u_x + rho * u_y - rho * u_y

                    else:
                                    
                    #A_n = gama * dx/dy
                    #A_s = gama * dx/dy
                    A_n = A_s = 0.0
                    A_e = 0.0
                    B_P = A_P_0 * phi_values_old[i , j] + A_CC * phi_CC_right
                    A_P = A_P_T + A_e + A_w + A_n + A_s + A_CC
                    phi_W = phi_values[i-1 , j]
                    phi_E = phi_CC_right

                else: ## Volumes internos
                    if interpol =="cds":
                        A_e = gama * dy/dx - rho*u/2
                        A_w = gama * dy/dx + rho*u/2
                    if interpol == "uds":
                        if u > 0:
                            A_e = gama * dy/dx
                            A_w = rho * u + gama * dy/dx
                        else:
                            A_e = gama * dy/dx - rho * u
                            A_w = gama * dy/dx
                    if interpol =="expo":
                        A_e = rho * u / ((np.exp(Pe))-1)           
                        A_w =  rho * u * ((np.exp(Pe))/((np.exp(Pe))-1))                                     
                    #A_n = gama * dx/dy
                    #A_s = gama * dx/dy
                    A_n = A_s = 0.0
                    B_P = A_P_0 * phi_values_old[i , j]
                    A_P = A_P_T + A_e + A_w + A_n + A_s
                    phi_W = phi_values[i - 1 , j]
                    phi_E = phi_values_iter[i + 1, j]

                phi_N = phi_S = 0.0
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
    if RESIDUAL <= TOL:
        print(f"Convergiu em {k_iter} iterações")
    else:
        print(f"Limite de iterações atingido, resíduo = {RESIDUAL: .3}")
    phi_values_old = phi_values.copy()
np.savetxt(f"resultados/phi_{interpol}_u{u}.txt", np.column_stack((x_values, phi_values)))
a=1 ## Apenas uma linha para permitir o debug

#Para comparar com o analitico
Pe_L = rho * u * L_x /gama
phi_ex = (np.exp(Pe_L * (x_values/L_x -1)) - np.exp(-Pe_L)) / (1 - np.exp(-Pe_L))
np.savetxt(f"resultados/exata_u{u}.txt", np.column_stack((x_values, phi_ex)))