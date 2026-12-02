      real    :: SizeX, SizeY, f0, beta, x0, y0, dx, dy, x_mid, y_mid
      real    :: xw, rx, ry, r2
      integer :: i, j

      SizeX = 25.6e3
      SizeY = 12.8e3
      f0    = 1.0e-4
      beta  = 0.

      dx    = SizeX / gnx
      dy    = SizeY / gny
      x_mid = 0.5 * SizeX
      y_mid = 0.5 * SizeY

# ifdef MPI
      x0 = dx * dble(iSW_corn)
      y0 = dy * dble(jSW_corn)
# else
      x0 = 0.
      y0 = 0.
# endif

      do j = -1, ny+2
        do i = -1, nx+2
          xr(i,j) = x0 + dx*(dble(i) - 0.5D0) - x_mid
          yr(i,j) = y0 + dy*(dble(j) - 0.5D0)
          pm(i,j) = 1. / dx
          pn(i,j) = 1. / dy
          f(i,j)  = f0
# ifdef EW_PERIODIC
          ! Wrap x periodically so halo geometry matches across periodic seam
          xw = xr(i,j) - SizeX * nint(xr(i,j) / SizeX)
# else
          xw = xr(i,j)
# endif
          rx = xw / 1400.
          ry = (yr(i,j) - y_mid) / 1400.
          r2 = rx*rx + ry*ry
          ! Steep 3D Gaussian seamount (140 m summit in 500 m water -> rx1 ~ 5.2)
          h(i,j) = 500. - 360.*exp(-r2)
        enddo
      enddo

# ifdef MASKING
      do j = -1, ny+2
        do i = -1, nx+2
          rmask(i,j) = 1.
#  ifdef TEST_ISLAND
          ! Masked island straddling MPI seam (x=0, y=6400)
          if (abs(xr(i,j) - 400.) <= 600. .and.
     &        abs(yr(i,j) - 6400.) <= 600.) then
            rmask(i,j) = 0.
          endif
#  endif
        enddo
      enddo
# endif
