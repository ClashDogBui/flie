"""
@author: Celine Soeiro
@description: Izhikevich Model
The Izhikevich model can be represented through an 2-D system of differential 
equations:
    
    dvdt = 0.04*v*v + 5*v + 140 - u + I
    dudt = a*(b*v - u)
    
    with conditions: 
        if v >= 30mV, then v = c and u = u + d
    
    for excitatory neurons: 
        (ai,bi) = (a,b)
        (ci,di) = (c,d) + (15, -6)r**2
    for inhibitory neurons:
        (ai,bi) = (a,b) + (0.08, -0.05)*r
        (ci,di) = (c,d)
    u: Equation variable - Represents membrane recovery variable
    v: Equation variable - Represents membrane potential of the neuron
    a: Equation parameter - Time scale of the recovery variable u
    b: Equation parameter - Sensitivity of u to the fluctuations in v
    c: Equation parameter - After-spike reset value of v
    d: Equation parameter - After-spike reset value of u
    
    excitatory_neurons: Number of excitatory neurons
    inhibitory_neurons: Number of inhibitory neurons
    excitatory_vector: Column vector of excitatory neurons
    inhibitory_vector: Column vector of inhibitory neurons
"""

import numpy as np
from random import seed, random
import matplotlib.pyplot as plt

params = {'a': 0.02, 'b': 0.2, 'c': -65, 'd': 8}
neuron_type = 'excit'
current_value = 10
current_start = 100
current_finish = 900
voltage_pick = 30
simulation_time = 100
time_step = 0.1
neurons = 1

seed(1)

# Parameters according Izhikevich article 
random_factor = random()

if (neuron_type == 'excitory' or 'excit'):
    a = params['a']
    b = params['b']
    c = params['c'] + 15*random_factor**2
    d = params['d'] - 6*random_factor**2

elif (neuron_type == 'inhibitory' or 'inib'):
    a = params['a'] + 0.08*random_factor
    b = params['b'] - 0.05*random_factor
    c = params['c']
    d = params['d']
    
time = np.arange(0, simulation_time + time_step, time_step) 

I = np.zeros(len(time))
I[current_start:current_finish] = current_value

v = np.zeros(len(time))    
v[0] = -65

u = np.zeros(len(time))    
u[0] = b*v[0]

# Izhikevich neuron equations
def dvdt(v, u, I):
    return 0.04*v**2 + 5*v + 140 - u + I

def dudt(v,u):
    return a*(b*v - u)

fired = []

for t in range(1, len(time)):     
    vc = v[t - 1]
    uc = u[t - 1]
    Ic = I[t - 1]
    
    if (vc >= voltage_pick):
        vc = v[t]
        v[t] = c
        u[t] = uc + d
        fired.append(t)
    
    else:        
        # solve using Euler
        dv = dvdt(vc, uc, Ic)
        du = dudt(vc, uc)
        v[t] = vc + dv*time_step
        u[t] = uc + du*time_step


fig, axs = plt.subplots(3, sharex=True, figsize=(7,8))
fig.suptitle("Regular Spiking")
axs[0].plot(v)
axs[0].set_title('v')
axs[0].grid()

axs[1].plot(u)
axs[1].set_title('u')
axs[1].grid()

axs[2].plot(I)
axs[2].set_title('I x t')
axs[2].grid()