      integer :: i, j, k
      real    :: SizeX, SizeY, x_fil, xw, fil, spice, T_val, S_val
      real    :: xu, yu, xv, yv, u0_gyre, uu, vv

#ifdef EXACT_RESTART
      forw_start = ntstart
#endif

      SizeX   = 25.6e3
      SizeY   = 12.8e3
      x_fil   = -3500.
      u0_gyre = 0.35

      do j = -1, ny+2
        do i = -1, nx+2
          zeta(i,j,1) = 0.
          zeta(i,j,2) = 0.
# ifdef EW_PERIODIC
          xw = xr(i,j) - SizeX * nint(xr(i,j) / SizeX)
          yu = yr(i,j)
          uu = u0_gyre * sin(pi*yu/SizeY)
          vv = 0.
          fil = exp(-((xw - x_fil)/1800.)**2)
# else
          ! Exact halo-consistent coordinates for u(i,j) and v(i,j)
          xu = xr(i,j) - 0.5/pm(i,j) + 0.5*SizeX
          yu = yr(i,j)
          uu = -u0_gyre * sin(pi*xu/SizeX) * cos(pi*yu/SizeY)
          xv = xr(i,j) + 0.5*SizeX
          yv = yr(i,j) - 0.5/pn(i,j)
          vv =  u0_gyre * (SizeY/SizeX) * cos(pi*xv/SizeX)
     &                  * sin(pi*yv/SizeY)
          fil = exp(-((xr(i,j) - x_fil)/1800.)**2)
# endif
          ubar(i,j,1) = uu
          ubar(i,j,2) = uu
          vbar(i,j,1) = vv
          vbar(i,j,2) = vv
# ifdef MASKING
          ubar(i,j,1) = ubar(i,j,1)*umask(i,j)
          ubar(i,j,2) = ubar(i,j,2)*umask(i,j)
          vbar(i,j,1) = vbar(i,j,1)*vmask(i,j)
          vbar(i,j,2) = vbar(i,j,2)*vmask(i,j)
# endif
          spice = 1.0*sin(2.*pi*yr(i,j)/SizeY)
          do k = 1, nz
            T_val = 9. + 9.*exp(z_r(i,j,k)/140.)
     &            + 2.0*fil*exp(z_r(i,j,k)/60.)
# ifdef SALINITY
            T_val = T_val + spice*exp(z_r(i,j,k)/160.)
            S_val = 34.5 + 0.30*spice*exp(z_r(i,j,k)/160.)
     &            + 0.5*(1. - exp(z_r(i,j,k)/160.))
            t(i,j,k,1,isalt) = S_val
            t(i,j,k,2,isalt) = S_val
# endif
            t(i,j,k,1,itemp) = T_val
            t(i,j,k,2,itemp) = T_val
            u(i,j,k,1) = uu
            u(i,j,k,2) = uu
            v(i,j,k,1) = vv
            v(i,j,k,2) = vv
# ifdef MASKING
            t(i,j,k,1,itemp) = t(i,j,k,1,itemp)*rmask(i,j)
            t(i,j,k,2,itemp) = t(i,j,k,2,itemp)*rmask(i,j)
#  ifdef SALINITY
            t(i,j,k,1,isalt) = t(i,j,k,1,isalt)*rmask(i,j)
            t(i,j,k,2,isalt) = t(i,j,k,2,isalt)*rmask(i,j)
#  endif
            u(i,j,k,1) = u(i,j,k,1)*umask(i,j)
            u(i,j,k,2) = u(i,j,k,2)*umask(i,j)
            v(i,j,k,1) = v(i,j,k,1)*vmask(i,j)
            v(i,j,k,2) = v(i,j,k,2)*vmask(i,j)
# endif
          enddo
        enddo
      enddo
