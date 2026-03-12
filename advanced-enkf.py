import numpy as np
import matplotlib.pyplot as plt
import socket
from time import sleep

from azure.digitaltwins.core import DigitalTwinsClient
from azure.identity import InteractiveBrowserCredential

# ===== NEW IMPLEMENTATION =====
# Red noise parameters (Eq. 28 Page 232)
alpha_red = 0.9
q_prev = np.zeros(2)

# Ensemble inflation factor (Eq. 1 Page 223)
inflation_factor = 1.02

# Adaptive parameters
beta_R = 0.95
gamma_Q = 0.01
# ===== END NEW =====


# Constants for Digital Twins
DIGITAL_TWINS_URL = "https://Br-Twin.api.sea.digitaltwins.azure.net"  

def initialize_client():
    try:
        credential = InteractiveBrowserCredential()  
        client = DigitalTwinsClient(DIGITAL_TWINS_URL, credential)
        print("Digital Twins client initialized with browser authentication.")
        return client
    except Exception as e:
        print(f"Failed to initialize Digital Twins client: {e}")
        return None

def update_digital_twin_property(client, twin_id, property_name, value):
    if client is None: return
    patch = [{"op": "add", "path": f"/{property_name}", "value": value}]
    try:
        client.update_digital_twin(twin_id, patch)
    except Exception as e:
        print(f"❌ Failed to update {twin_id}.{property_name}: {e}")

def get_signal_value(client, twin_id, property_name):
    if client is None: return 0
    try:
        twin = client.get_digital_twin(twin_id)
        return twin.get(property_name, 0)
    except Exception as e:
        return 0


# ==========================================================
# 1. REACTOR + JACKET MODEL (Physics Model)
# ==========================================================
def reactor_model(x, Fc, params, dt):

    Tr = x[0]
    Tj = x[1]

    # Heat loss
    Qloss = params["alpha"] * (Tr - params["Tamb"])

    # Reactor temperature equation
    dTr = (
        params["Qr"]
        - params["UA"] * (Tr - Tj)
        + params["Qh"]
        - Qloss
    ) / params["mcp_r"]

    # Jacket temperature equation
    dTj = (
        params["UA"] * (Tr - Tj)
        - Fc * params["Cpc"] * (Tj - params["Tc"])
    ) / params["mcp_j"]

    Tr_next = Tr + dTr * dt
    Tj_next = Tj + dTj * dt

    return np.array([Tr_next, Tj_next])


# ==========================================================
# 2. INITIALIZE ENSEMBLE
# ==========================================================
def initialize_ensemble(x0, P0, N):

    ensemble = np.zeros((N, len(x0)))

    for i in range(N):
        ensemble[i] = np.random.multivariate_normal(x0, P0)

    return ensemble


# ===== NEW IMPLEMENTATION =====
# Red noise generator (Eq. 28 Page 232)
def generate_red_noise(Q):
    global q_prev
    w = np.random.normal(0,1,2)
    q = alpha_red*q_prev + np.sqrt(1-alpha_red**2)*w
    q_prev = q
    return q*np.sqrt(np.diag(Q))


# Ensemble Inflation (Eq. 1 Page 223)
def ensemble_inflation(ensemble):
    mean = np.mean(ensemble,axis=0)
    for i in range(len(ensemble)):
        ensemble[i] = mean + inflation_factor*(ensemble[i]-mean)
    return ensemble


# Adaptive Q update (Page 233 concept)
def adaptive_Q(Q,error):
    return Q + gamma_Q*(error**2)*np.eye(2)
# ===== END NEW =====


# ==========================================================
# 3. PREDICTION STEP
# ===================
# =======================================
def predict(ensemble, Fc, params, dt, Q):

    N = ensemble.shape[0]
    n = ensemble.shape[1]

    for i in range(N):

        # ===== NEW IMPLEMENTATION =====
        noise = generate_red_noise(Q)
        # ===== END NEW =====

        ensemble[i] = reactor_model(
            ensemble[i], Fc, params, dt
        ) + noise

    return ensemble


# ==========================================================
# 4. APPLY PHYSICAL CONSTRAINTS
# ==========================================================
def apply_constraints(ensemble):

    ensemble[:, 0] = np.maximum(ensemble[:, 0], 0)
    ensemble[:, 1] = np.maximum(ensemble[:, 1], 0)

    return ensemble


# ==========================================================
# 5. UPDATE STEP (EnKF)
# ==========================================================
def update(ensemble, y_measured, R):

    N = ensemble.shape[0]
    n = ensemble.shape[1]

    # We measure only Tr
    y_pred = ensemble[:, 0]

    x_mean = np.mean(ensemble, axis=0)
    y_mean = np.mean(y_pred)

    Pxy = np.zeros((n, 1))
    Pyy = 0.0

    for i in range(N):
        dx = (ensemble[i] - x_mean).reshape(-1, 1)
        dy = y_pred[i] - y_mean

        Pxy += dx * dy
        Pyy += dy * dy

    Pxy /= (N - 1)
    Pyy /= (N - 1)

    # ===== NEW IMPLEMENTATION =====
    innovation = y_measured - y_mean
    R = beta_R*R + (1-beta_R)*(innovation**2)
    # ===== END NEW =====

    K = Pxy / (Pyy + R)

    for i in range(N):
        innovation = y_measured - y_pred[i]
        ensemble[i] += (K.flatten() * innovation)

    return ensemble,R


# ==========================================================
# 6. MAIN PROGRAM (PHYSICAL REACTOR INTERFACE)
# ==========================================================
if __name__ == "__main__":

    adt_client = initialize_client()
    if adt_client:
        print("Authenticating with Azure Digital Twins. Please check your browser...")
        get_signal_value(adt_client, 'Controls', 'CoolantFlow')
        print("Authentication complete!")

    HOST = '192.168.0.1'
    PORT = 8080

    params = {
        "UA": 27.0,
        "Qh": 650.0,
        "Qr": 500.0,
        "alpha": 1.0,
        "Tamb": 27.0,
        "mcp_r": 5000.0,
        "mcp_j": 3000.0,
        "Cpc": 4.18,
        "Tc": 27.0
    }

    dt = 0.5
    N = 50

    P0 = np.eye(2) * 0.5
    Q = np.eye(2) * 0.05
    R = 0.5

    ensemble = None

    measured_history = []
    estimated_Tr_history = []
    tr_error_history = []

    plt.ion()
    fig, (ax1, ax3) = plt.subplots(2, 1, figsize=(10, 8))

    line_m_tr, = ax1.plot([], [], 'r--', label="Measured Tr")
    line_e_tr, = ax1.plot([], [], 'b-', label="Estimated Tr (EnKF)")

    ax1.legend()
    ax1.grid(True)

    line_err_tr, = ax3.plot([], [], 'r-', label="Error")
    ax3.legend()
    ax3.grid(True)

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:

            s.connect((HOST, PORT))
            step_count = 0

            while True:

                data = s.recv(1024)

                if not data:
                    break

                Tr1 = round(int(data[6:10])/4095*100, 2)
                y_measured = round(Tr1 * 1.224, 2) + 1.58
                Tj_measured = round(int(data[11:15])/4095*100, 2)
                Tc_measured = round(int(data[16:20])/4095*100, 2)

                params["Tc"] = Tc_measured

                if ensemble is None:

                    x0_first = np.array([y_measured, Tj_measured])
                    ensemble = initialize_ensemble(x0_first, P0, N)
                    continue


                # ===== ENKF STEP =====
                ensemble = predict(ensemble, 1.0, params, dt, Q)

                # ===== NEW IMPLEMENTATION =====
                ensemble = ensemble_inflation(ensemble)
                # ===== END NEW =====

                ensemble = apply_constraints(ensemble)

                ensemble,R = update(ensemble, y_measured, R)

                ensemble = apply_constraints(ensemble)

                x_est = np.mean(ensemble, axis=0)

                tr_error = abs(y_measured - x_est[0])

                # ===== NEW IMPLEMENTATION =====
                Q = adaptive_Q(Q,tr_error)
                # ===== END NEW =====

                measured_history.append(y_measured)
                estimated_Tr_history.append(x_est[0])
                tr_error_history.append(tr_error)

                step_count += 1

                print(step_count,y_measured,x_est[0])

                sleep(dt)

    except KeyboardInterrupt:
        print("Stopped")
