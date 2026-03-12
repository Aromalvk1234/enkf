import numpy as np
import matplotlib.pyplot as plt
import socket
from time import sleep

from azure.digitaltwins.core import DigitalTwinsClient
from azure.identity import InteractiveBrowserCredential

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


# ==========================================================
# 3. PREDICTION STEP
# ==========================================================
def predict(ensemble, Fc, params, dt, Q):

    N = ensemble.shape[0]
    n = ensemble.shape[1]

    for i in range(N):

        noise = np.random.multivariate_normal(np.zeros(n), Q)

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

    K = Pxy / (Pyy + R)

    for i in range(N):
        innovation = y_measured - y_pred[i]
        ensemble[i] += (K.flatten() * innovation)

    return ensemble


# ==========================================================
# 6. MAIN PROGRAM (PHYSICAL REACTOR INTERFACE)
# ==========================================================
if __name__ == "__main__":

    adt_client = initialize_client()
    if adt_client:
        print("Authenticating with Azure Digital Twins. Please check your browser...")
        # Make an initial call to trigger the interactive browser authentication BEFORE connecting to the reactor
        get_signal_value(adt_client, 'Controls', 'CoolantFlow')
        print("Authentication complete!")

    # Connection Parameters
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
        "Tc": 27.0 # Updated from reactor
    }

    dt = 0.5  # Match the loop sleep time
    N = 50


    P0 = np.eye(2) * 0.5

    Q = np.eye(2) * 0.05
    R = 0.5

    ensemble = None

    # Lists to store history
    measured_history = []
    estimated_Tr_history = []
    
    tr_error_history = []

    # --- Setup Real-time Plotting ---
    plt.ion()
    fig, (ax1, ax3) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Reactor Plot Setup (Top)
    line_m_tr, = ax1.plot([], [], 'r--', label="Measured Tr")
    line_e_tr, = ax1.plot([], [], 'b-', label="Estimated Tr (EnKF)")
    ax1.set_title("Reactor Temperature Tracking")
    ax1.set_xlabel("Time Step")
    ax1.set_ylabel("Temperature (°C)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Reactor Error Plot (Bottom)
    line_err_tr, = ax3.plot([], [], 'r-', label="Tr Abs Error")
    ax3.set_title("Reactor Temp Abs Error (°C)")
    ax3.set_xlabel("Time Step")
    ax3.set_ylabel("Error (°C)")
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()

    print(f"----- CONNECTING TO REACTOR AT {HOST}:{PORT} -----")
    
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(5.0) # Add timeout to prevent indefinite hanging
            s.connect((HOST, PORT))
            print("Connected successfully. Starting EnKF...\n")

            step_count = 0
            while True:
                # Read controls from ADT
                Op0_val = get_signal_value(adt_client, 'Controls', 'CoolantFlow')
                Op0 = 100 - Op0_val
                Op1 = get_signal_value(adt_client, 'Controls', 'HeaterCurrent')

                print(f"Twin Controls -> CoolantFlow (Op0_val): {Op0_val},  Mapped Op0: {Op0}, HeaterCurrent (Op1): {Op1}")

                # Update Fc based on Op0
                Fc = (100 - Op0) / 100.0 * 1.0 

                # 1. Output frame conversion (Prepare control signals)
                Op_frame = bytes(str(round(Op0 * 2.55) + 1000) + str(round(Op1 * 2.55) + 2000) + '.', 'utf-8')
                s.sendall(Op_frame)
                
                # 2. Receive and parse measurement data
                try:
                    data = s.recv(1024)
                except socket.timeout:
                    print("Socket timeout: No data received from reactor.")
                    continue

                if not data:
                    print("Connection lost: Received empty data.")
                    break
                    
                try:
                    # Parsing logic
                    if len(data) < 20:
                        print(f"Incomplete data frame received ({len(data)} bytes): {data}")
                        y_measured = None
                    else:
                        Tr1 = round(int(data[6:10])/4095*100, 2)
                        y_measured = round(Tr1 * 1.224, 2) + 1.58
                        Tj_measured = round(int(data[11:15])/4095*100, 2)
                        Tc_measured = round(int(data[16:20])/4095*100, 2)
                        
                        # Filtering: Ignore measurements outside 15-75 range
                        if not (15 <= y_measured <= 75 and 15 <= Tj_measured <= 75 and 15 <= Tc_measured <= 75):
                            print(f"Out-of-range data: Tr={y_measured}, Tj={Tj_measured}, Tc={Tc_measured}")
                            print(f"Raw data was: {data}")
                            y_measured = None
                        else:
                            # Send to ADT Twin
                            update_digital_twin_property(adt_client, "Temps", "Tr", y_measured)
                            update_digital_twin_property(adt_client, "Temps", "Tj", Tj_measured)
                            update_digital_twin_property(adt_client, "Temps", "Tc", Tc_measured)

                            # Update dynamic parameters
                            params["Tc"] = Tc_measured

                            if ensemble is None:
                                x0_first = np.array([y_measured, Tj_measured])
                                ensemble = initialize_ensemble(x0_first, P0, N)
                                print(f"Ensemble initialized: Tr={y_measured:.2f}, Tj={Tj_measured:.2f}")
                                continue
                    
                except (ValueError, IndexError, StopIteration) as e:
                    print(f"Parsing error: {e} | Data: {data}")
                    y_measured = None

                if ensemble is None or y_measured is None:
                    # Wait for the first valid initialization or valid frame
                    if ensemble is None:
                        print("Waiting for valid initial Tr/Tj to start ensemble...")
                    else:
                        print("Skipping step due to invalid/incomplete measurement.")
                    sleep(dt)
                    continue

                # 3. EnKF Step
                ensemble = predict(ensemble, Fc, params, dt, Q)
                ensemble = apply_constraints(ensemble)
                
                # Only perform update (measurement correction) if we got a valid reading
                if y_measured is not None:
                    ensemble = update(ensemble, y_measured, R)
                    ensemble = apply_constraints(ensemble)

                x_est = np.mean(ensemble, axis=0)
                step_count += 1

                # Calculate Error and Status
                tr_error = abs(y_measured - x_est[0])
                predicted_tr = float(x_est[0])
                status = "good prediction" if tr_error < 2.5 else "bad prediction"

                # Update states to Twin
                update_digital_twin_property(adt_client, "States", "PredictedTr", predicted_tr)
                update_digital_twin_property(adt_client, "States", "Status", status)

                # Store history
                measured_history.append(y_measured)
                estimated_Tr_history.append(x_est[0])
                tr_error_history.append(tr_error)

                # 4. Update Real-time Plots
                time_steps = np.arange(1, len(measured_history) + 1)
                
                # Apply Savitzky-Golay filter for plotting only
                from scipy.signal import savgol_filter
                window_length = min(11, len(measured_history)) # Ensure window length is not greater than data size
                if window_length % 2 == 0:
                    window_length -= 1 # Window length must be odd
                
                if window_length >= 3:
                    smooth_m_tr = savgol_filter(measured_history, window_length, 2)
                    smooth_e_tr = savgol_filter(estimated_Tr_history, window_length, 2)
                else:
                    smooth_m_tr = measured_history
                    smooth_e_tr = estimated_Tr_history

                line_m_tr.set_data(time_steps, smooth_m_tr)
                line_e_tr.set_data(time_steps, smooth_e_tr)
                line_err_tr.set_data(time_steps, tr_error_history)

                # Auto-scale axes
                for ax in [ax1, ax3]:
                    ax.relim()
                    ax.autoscale_view()
                
                plt.draw()
                plt.pause(0.01)

                print(f"Step {step_count} | Measured Tr : {y_measured:.2f} °C | Estimated Tr: {x_est[0]:.2f} °C")
                print(f"           | Error Tr    : {tr_error:.2f} °C ({status})")
                print("-----------------------------------------------------------------")

                sleep(dt)

    except KeyboardInterrupt:
        print("\n----- STOPPING DIGITAL TWIN -----")
    except Exception as e:
        print(f"\nAn error occurred: {e}")

    print("\n----- SUMMARY -----")
    plt.ioff()
    if len(measured_history) > 0:
        print(f"Data points collected: {len(measured_history)}")
        print("Final plots displayed. Close window to exit.")
        plt.show()
    else:
        print("No data collected.")