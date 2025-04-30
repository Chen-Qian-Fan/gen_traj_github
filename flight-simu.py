import numpy as np
import matplotlib.pyplot as plt

# Constants
g = 9.81  # gravitational acceleration (m/s^2)
dt = 0.1  # time step (s)
steps = 2000  # total simulation steps

# Initial conditions
v0 = 150.0  # initial speed (m/s)
theta0 = 0.0  # initial flight path angle (radians)
psi_s0 = np.deg2rad(0.0)  # initial heading angle (radians)

# Control inputs for steady level turn
turn_radius = 1000.0  # desired turn radius (m)
gamma_s = np.arctan(v0**2 / (g * turn_radius))  # speed roll angle for steady turn
ny = 1 / np.cos(gamma_s)  # correct normal load factor to maintain level flight
nx = 0.0  # tangential overload (steady speed)

# Initialize storage arrays
v = np.zeros(steps)
theta = np.zeros(steps)
psi_s = np.zeros(steps)
x = np.zeros(steps)
y = np.zeros(steps)
z = np.zeros(steps)

# Set initial values
v[0] = v0
theta[0] = theta0
psi_s[0] = psi_s0
z[0] = 1000.0  # initial altitude set to 1000 meters

# Simulation loop
for i in range(steps-1):
    # Differential equations
    theta_dot = g / v[i] * (ny * np.cos(gamma_s) - np.cos(theta[i]))
    v_dot = g * (nx - np.sin(theta[i]))
    psi_s_dot = -g / v[i] * (ny * np.sin(gamma_s)) / np.cos(theta[i])

    # Update states
    theta[i+1] = theta[i] + theta_dot * dt
    v[i+1] = v[i] + v_dot * dt
    psi_s[i+1] = psi_s[i] + psi_s_dot * dt

    # Update positions
    vx = v[i] * np.cos(theta[i]) * np.cos(psi_s[i])
    vy = v[i] * np.cos(theta[i]) * np.sin(psi_s[i])
    vz = v[i] * np.sin(theta[i])

    x[i+1] = x[i] + vx * dt
    y[i+1] = y[i] + vy * dt
    z[i+1] = z[i] + vz * dt

# Plot the trajectory
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
ax.plot(x, y, z)
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z (m)')
ax.set_title('Aircraft Trajectory - Corrected Steady Level Turn')
ax.grid(True)
plt.show()
