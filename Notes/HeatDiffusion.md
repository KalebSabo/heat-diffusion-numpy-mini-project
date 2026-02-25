# Heat Diffusion
- The rate at which a point's temperature changes over time is proportional to how different its temperature is from its neighbors
    - $\frac{\partial T}{\partial t} = a (\frac{\partial^2 T}{\partial x^2} + \frac{\partial T}{\partial y^2})$

## Simulation Notes
- The sim showcases a learning of **Numpy and heat diffusion** but, there is also learning of **dimensional analysis**.
    - Why do we use a 'normalized' version of the system instead of actually modeling something, like copper. 
    - We want to get after the *underlying system*.
        - That way we can easily conceptualize the system to its core components.
        - Its like an automation step, even if you change the material it still is the same core mathematics involved. 

## The Laplacian
- A point is the average of its 4 neighbors minus it's own value
    - it is a second derivative (acceleration)
    - "how fast is it speeding up"
- Measures *curvature* rather than slope
    - its the second derivative but extended in all directions at once
- ∇²T = ∂²T/∂x² + ∂²T/∂y²
    - ∂ = partial derivative
    - T = Absolute Temperature (Kelvin)
    - ∂²T/∂x² = comparison of x neighbors
    - ∂²T/∂y² = comparison of y neighbors

### Courant-Friedriches-Lewy Condition
- "For a simulation that propagates something through a grid (heat, waves, fluid), the time step 
must be small enough that the thing being propagated cannot jump more than one cell per step."