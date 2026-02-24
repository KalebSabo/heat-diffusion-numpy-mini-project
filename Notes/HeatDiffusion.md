# Heat Diffusion
- The rate at which a point's temperature changes over time is proportional to how different its temperature is from its neighbors
    - $\frac{\partial T}{\partial t} = a (\frac{\partial^2 T}{\partial x^2} + \frac{\partial T}{\partial y^2})$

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