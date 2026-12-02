      integer :: i, j, k
      real    :: SizeX, SizeY, ph1, ph2, ph3, ph4
      real    :: y_front, phi_f, h_ml, z_arg, z_eff
      real    :: T_val, S_val, dT_sp, dS_sp, sig0, sqrtS, p1, p2
      real    :: alpha_T, beta_S, dbdy, wall_tap, yu, dz
      real, parameter :: er00=999.842594, er01=6.793952E-2,
     &   er02=-9.095290E-3, er03=1.001685E-4, er04=-1.120083E-6,
     &   er05=6.536332E-9,  er10=0.824493,    er11=-4.08990E-3,
     &   er12=7.64380E-5,   er13=-8.24670E-7, er14=5.38750E-9,
     &   erS0=-5.72466E-3,  erS1=1.02270E-4,  erS2=-1.65460E-6,
     &   er20=4.8314E-4

#ifdef EXACT_RESTART
      forw_start = ntstart
#endif

      SizeX   = 128.0e3
      SizeY   =  96.0e3
      alpha_T = 2.0e-4
      beta_S  = 7.6e-4

      do j = -1, ny+2
        do i = -1, nx+2
          zeta(i,j,1) = 0.
          zeta(i,j,2) = 0.

          ! Meandering baroclinic shelfbreak front (seeds modes 1, 2, 3, 4)
          ph1 = 2.0*pi*xr(i,j)/SizeX
          ph2 = 4.0*pi*xr(i,j)/SizeX
          ph3 = 6.0*pi*xr(i,j)/SizeX
          ph4 = 8.0*pi*xr(i,j)/SizeX
          y_front = 44.0e3 + 2.8e3*sin(ph1)
     &            + 1.6e3*cos(ph3) + 1.2e3*sin(ph4)
          phi_f = tanh((yr(i,j) - y_front) / 8.5e3)

          ! Smooth surface mixed layer (35 m shelf -> 55 m offshore)
          h_ml = 45.0 + 10.0*phi_f

          do k = 1, nz
            z_arg = z_r(i,j,k) + h_ml
            z_eff = -0.5*(sqrt(z_arg*z_arg + 144.0) - z_arg)

            ! Realistic thermocline + shelfbreak front + deep-slope spice
            dT_sp = 0.9*sin(ph1)*exp(-((z_r(i,j,k) + 320.0)/140.0)**2)
            dS_sp = 0.24*sin(ph1)*exp(-((z_r(i,j,k) + 320.0)/140.0)**2)

            T_val = 4.0 + (11.5 + 2.4*phi_f)*exp(z_eff / 300.0) + dT_sp
            S_val = 34.8 - 0.75*exp(z_eff / 300.0)
     &            + 0.35*phi_f*exp(z_eff / 300.0) + dS_sp

            t(i,j,k,1,itemp) = T_val
            t(i,j,k,2,itemp) = T_val
            t(i,j,k,1,isalt) = S_val
            t(i,j,k,2,isalt) = S_val

            ! Passive tracer 3 (p_iso): pure function of exact nonlinear sigma_0
            ! (zero at surface and abyss; centered on steep slope pycnocline)
            sqrtS = sqrt(max(0., S_val))
            sig0 = (er00 - 1000.0)
     &           + T_val*(er01 + T_val*(er02 + T_val*(er03 + T_val*(
     &                    er04 + T_val*er05))))
     &           + S_val*(er10 + T_val*(er11 + T_val*(er12 + T_val*(
     &                    er13 + T_val*er14)))
     &                  + sqrtS*(erS0 + T_val*(erS1 + T_val*erS2))
     &                  + S_val*er20)
            p1 = exp(-((sig0 - 26.55)/0.38)**2)
            t(i,j,k,1,3) = p1
            t(i,j,k,2,3) = p1

            ! Passive tracer 4 (p_sp): along-isopycnal dye front
            p2 = 0.5*(1.0 + tanh((yr(i,j) - y_front)/7.0e3))
     &         * exp(-((z_r(i,j,k) + 200.0)/180.0)**2)
            t(i,j,k,1,4) = p2
            t(i,j,k,2,4) = p2
          enddo
        enddo
      enddo

! Thermal-wind balanced zonal jet integrated upward from bottom u(k=1)=0
      do j = -1, ny+2
        do i = -1, nx+2
          u(i,j,1,1) = 0.
          v(i,j,1,1) = 0.
          u(i,j,1,2) = 0.
          v(i,j,1,2) = 0.
          ubar(i,j,1) = 0.
          ubar(i,j,2) = 0.
          vbar(i,j,1) = 0.
          vbar(i,j,2) = 0.
        enddo
      enddo

      do j = 0, ny+1
        yu = yr(1,j)
        wall_tap = sin(pi*min(max(yu/SizeY, 0.), 1.))**2
        do i = 0, nx+1
          do k = 2, nz
            dz = 0.25*( (z_r(i,j,k)   - z_r(i,j,k-1))
     &                + (z_r(i-1,j,k) - z_r(i-1,j,k-1)) )
            dbdy = 0.25*g*pn(i,j)*(
     &        alpha_T*( (t(i,j+1,k,1,itemp) - t(i,j-1,k,1,itemp))
     &                + (t(i,j+1,k-1,1,itemp) - t(i,j-1,k-1,1,itemp)) )
     &       - beta_S*( (t(i,j+1,k,1,isalt) - t(i,j-1,k,1,isalt))
     &                + (t(i,j+1,k-1,1,isalt) - t(i,j-1,k-1,1,isalt)) ))
            u(i,j,k,1) = u(i,j,k-1,1) - wall_tap*(dbdy/f(i,j))*dz
            u(i,j,k,2) = u(i,j,k,1)
            v(i,j,k,1) = 0.
            v(i,j,k,2) = 0.
          enddo
          do k = 1, nz
            ubar(i,j,1) = ubar(i,j,1)
     &                  + 0.5*(Hz(i,j,k) + Hz(i-1,j,k))*u(i,j,k,1)
          enddo
          ubar(i,j,1) = ubar(i,j,1) / (0.5*(h(i,j) + h(i-1,j)))
          ubar(i,j,2) = ubar(i,j,1)
        enddo
      enddo
