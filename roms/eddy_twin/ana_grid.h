      real    :: SizeX, SizeY, f0, x0, y0, dx, dy
      real    :: y_slope, h_shelf, h_deep, W_slope, phase1, phase2
      integer :: i, j

      SizeX   = 128.0e3
      SizeY   =  96.0e3
      f0      = 1.0e-4
      h_shelf = 180.0
      h_deep  = 1800.0
      W_slope = 8.5e3

      dx = SizeX / gnx
      dy = SizeY / gny

# ifdef MPI
      x0 = dx * dble(iSW_corn)
      y0 = dy * dble(jSW_corn)
# else
      x0 = 0.
      y0 = 0.
# endif

      do j = -1, ny+2
        do i = -1, nx+2
          xr(i,j) = x0 + dx*(dble(i) - 0.5D0)
          yr(i,j) = y0 + dy*(dble(j) - 0.5D0)
          pm(i,j) = 1. / dx
          pn(i,j) = 1. / dy
          f(i,j)  = f0

          ! Periodic 3D continental slope with submarine canyon/ridge meander
          phase1  = 2.0*pi*xr(i,j)/SizeX
          phase2  = 4.0*pi*xr(i,j)/SizeX
          y_slope = 36.0e3 + 4.0e3*sin(phase1) + 2.5e3*cos(phase2)
          h(i,j)  = h_shelf
     &            + 0.5*(h_deep - h_shelf)
     &              * (1.0 + tanh((yr(i,j) - y_slope)/W_slope))
        enddo
      enddo

# ifdef MASKING
      do j = -1, ny+2
        do i = -1, nx+2
          rmask(i,j) = 1.
        enddo
      enddo
# endif
