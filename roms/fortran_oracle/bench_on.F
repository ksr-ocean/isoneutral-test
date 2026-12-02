      program bench_on
      use redi_nonlocal_mod
      implicit none
      integer, parameter :: NMAX = 100
      integer :: N, icase, ncases, k, ierr_tot, nrep, irep
      real :: z_wL(0:NMAX), z_wR(0:NMAX), z_rL(NMAX), z_rR(NMAX)
      real :: HzL(NMAX), HzR(NMAX), hqL(NMAX), hqR(NMAX)
      real :: gamL(NMAX), gamR(NMAX), r1L(NMAX), q1L(NMAX)
      real :: r1R(NMAX), q1R(NMAX), thL(NMAX), thR(NMAX), kap(NMAX)
      integer :: b1L(NMAX), b1R(NMAX), b1L0(NMAX), b1R0(NMAX)
      real :: c1L(NMAX), wL(NMAX), c1R(NMAX), wR(NMAX), ws(NMAX)
      real :: c1L0(NMAX), wL0(NMAX), c1R0(NMAX), wR0(NMAX), ws0(NMAX)
      real :: max_wdiff, qp2, gstar, dx, dy, hL0, hR0, s, d
      real :: t0, t1, t_on, t_n2, rnum
      integer :: Ns(3), iN, mode

      qp2 = 0.0000172
      gstar = 1.e-4
      dx = 400.
      dy = 400.
      ierr_tot = 0
      max_wdiff = 0.

! --- 1. 600-case adversarial exactness stress test ---
      ncases = 600
      do icase = 1, ncases
        if (mod(icase, 3) == 1) then
          N = 32
        elseif (mod(icase, 3) == 2) then
          N = 64
        else
          N = 100
        endif
        call random_number(rnum)
        hL0 = 200. + 3800.*rnum
        call random_number(rnum)
        hR0 = 200. + 3800.*rnum
        z_wL(0) = -hL0
        z_wR(0) = -hR0
        do k = 1, N
          s = real(k) / real(N)
          z_wL(k) = -hL0 * (1. - s**1.4)
          z_wR(k) = -hR0 * (1. - s**1.3)
          HzL(k)  = z_wL(k) - z_wL(k-1)
          HzR(k)  = z_wR(k) - z_wR(k-1)
          z_rL(k) = 0.5*(z_wL(k-1) + z_wL(k))
          z_rR(k) = 0.5*(z_wR(k-1) + z_wR(k))
          kap(k)  = 1. + 0.5*s
        enddo

        mode = mod(icase, 5)
        do k = 1, N
          d = -z_rL(k)
          r1L(k) = 27.8 - 2.8*exp(-d/500.)
          q1L(k) = 4.6e-3 + 2.e-4*exp(-d/600.)
          d = -z_rR(k)
          r1R(k) = 27.85 - 2.7*exp(-d/450.)
          q1R(k) = 4.55e-3 + 2.5e-4*exp(-d/550.)
        enddo

        if (mode == 0) then
! Linear EOS with random inversions + exact ties
          do k = 1, N
            q1L(k) = 0.
            q1R(k) = 0.
            call random_number(rnum)
            if (rnum < 0.25) r1L(k) = r1L(k) + 0.3*(rnum - 0.125)
            call random_number(rnum)
            if (rnum < 0.25) r1R(k) = r1R(k) + 0.3*(rnum - 0.125)
          enddo
          r1R(N/2)   = r1L(N/2)
          r1R(N/2+1) = r1L(N/2)
        elseif (mode == 1) then
! SPLIT_EOS with surface ML + bottom BL inversions
          do k = N-10, N
            call random_number(rnum)
            r1L(k) = r1L(N-10) + 1.e-3*(rnum - 0.4)
            r1R(k) = r1R(N-10) + 1.e-3*(rnum - 0.4)
          enddo
          do k = 1, 5
            call random_number(rnum)
            r1L(k) = r1L(5) - 1.e-3*(rnum - 0.3)
            r1R(k) = r1R(5) - 1.e-3*(rnum - 0.3)
          enddo
        elseif (mode == 2) then
! SPLIT_EOS with strong random interior inversions
          do k = 1, N
            call random_number(rnum)
            r1L(k) = r1L(k) + 0.15*(rnum - 0.5)
            call random_number(rnum)
            r1R(k) = r1R(k) + 0.15*(rnum - 0.5)
          enddo
        elseif (mode == 3) then
! SPLIT_EOS with exact multi-level ties at same depth
          do k = 1, N
            z_wR(k) = z_wL(k)
            z_rR(k) = z_rL(k)
            HzR(k)  = HzL(k)
          enddo
          z_wR(0) = z_wL(0)
          do k = N/3, N/3+3
            r1R(k) = r1L(N/3)
            q1R(k) = q1L(N/3)
            r1L(k) = r1L(N/3)
            q1L(k) = q1L(N/3)
          enddo
        endif

        call nonlocal_col_geom(N, z_wL(0:N), z_rL(1:N), HzL(1:N),
     &     r1L(1:N), q1L(1:N), qp2, gstar,
     &     hqL(1:N), gamL(1:N), thL(1:N))
        call nonlocal_col_geom(N, z_wR(0:N), z_rR(1:N), HzR(1:N),
     &     r1R(1:N), q1R(1:N), qp2, gstar,
     &     hqR(1:N), gamR(1:N), thR(1:N))

        call nonlocal_face_weights(N, z_wL(0:N), z_wR(0:N), z_rL(1:N),
     &     z_rR(1:N), HzL(1:N), HzR(1:N), hqL(1:N), hqR(1:N),
     &     gamL(1:N), gamR(1:N), r1L(1:N), q1L(1:N), r1R(1:N),
     &     q1R(1:N), thL(1:N), thR(1:N), kap(1:N), dx, dy, qp2, gstar,
     &     SIGMA_HALF, .true., b1L(1:N), c1L(1:N), wL(1:N), b1R(1:N),
     &     c1R(1:N), wR(1:N), ws(1:N))

        call face_weights_n2_ref(N, z_wL(0:N), z_wR(0:N), z_rL(1:N),
     &     z_rR(1:N), HzL(1:N), HzR(1:N), hqL(1:N), hqR(1:N),
     &     gamL(1:N), gamR(1:N), r1L(1:N), q1L(1:N), r1R(1:N),
     &     q1R(1:N), thL(1:N), thR(1:N), kap(1:N), dx, dy, qp2, gstar,
     &     SIGMA_HALF, .true., b1L0(1:N), c1L0(1:N), wL0(1:N),
     &     b1R0(1:N), c1R0(1:N), wR0(1:N), ws0(1:N))

        do k = 1, N
          if (wL(k) > 0. .or. wL0(k) > 0.) then
            if (b1L(k) /= b1L0(k)) ierr_tot = ierr_tot + 1
            max_wdiff = max(max_wdiff,
     &         abs(wL(k) - wL0(k)) / max(1., abs(wL0(k))),
     &         abs(c1L(k) - c1L0(k)))
          endif
          if (wR(k) > 0. .or. wR0(k) > 0.) then
            if (b1R(k) /= b1R0(k)) ierr_tot = ierr_tot + 1
            max_wdiff = max(max_wdiff,
     &         abs(wR(k) - wR0(k)) / max(1., abs(wR0(k))),
     &         abs(c1R(k) - c1R0(k)))
          endif
          max_wdiff = max(max_wdiff,
     &       abs(ws(k) - ws0(k)) / max(1., abs(ws0(k))))
        enddo
      enddo
      write(*,'(A,I4,A,ES12.4)') 'STRESS 600 cases: idx_err=', ierr_tot,
     &   ' max_rel_diff=', max_wdiff
      if (ierr_tot > 0 .or. max_wdiff > 1.e-14) stop 1

! --- 2. Speed benchmark: O(N) vs O(N^2) at N = 32, 64, 100 ---
      Ns = (/ 32, 64, 100 /)
      nrep = 40000
      do iN = 1, 3
        N = Ns(iN)
        z_wL(0) = -1200.
        z_wR(0) = -1050.
        do k = 1, N
          s = real(k) / real(N)
          z_wL(k) = -1200.*(1. - s**1.3)
          z_wR(k) = -1050.*(1. - s**1.3)
          HzL(k)  = z_wL(k) - z_wL(k-1)
          HzR(k)  = z_wR(k) - z_wR(k-1)
          z_rL(k) = 0.5*(z_wL(k-1) + z_wL(k))
          z_rR(k) = 0.5*(z_wR(k-1) + z_wR(k))
          kap(k)  = 1. + 0.5*s
          d = -z_rL(k)
          r1L(k) = 27.8 - 2.8*exp(-d/400.)
          q1L(k) = 4.6e-3 + 2.e-4*exp(-d/500.)
          d = -z_rR(k)
          r1R(k) = 27.82 - 2.75*exp(-d/380.)
          q1R(k) = 4.58e-3 + 2.2e-4*exp(-d/480.)
        enddo
! Realistic 8-level surface mixed layer + 3-level bottom boundary layer
        do k = N-7, N
          r1L(k) = r1L(N-8) - 1.e-5*(k - (N-8))
          r1R(k) = r1R(N-8) - 1.e-5*(k - (N-8))
        enddo
        do k = 1, 3
          r1L(k) = r1L(4) + 1.e-5*(4 - k)
          r1R(k) = r1R(4) + 1.e-5*(4 - k)
        enddo
        call nonlocal_col_geom(N, z_wL(0:N), z_rL(1:N), HzL(1:N),
     &     r1L(1:N), q1L(1:N), qp2, gstar,
     &     hqL(1:N), gamL(1:N), thL(1:N))
        call nonlocal_col_geom(N, z_wR(0:N), z_rR(1:N), HzR(1:N),
     &     r1R(1:N), q1R(1:N), qp2, gstar,
     &     hqR(1:N), gamR(1:N), thR(1:N))

        call cpu_time(t0)
        do irep = 1, nrep
          call nonlocal_face_weights(N, z_wL(0:N), z_wR(0:N), z_rL(1:N),
     &       z_rR(1:N), HzL(1:N), HzR(1:N), hqL(1:N), hqR(1:N),
     &       gamL(1:N), gamR(1:N), r1L(1:N), q1L(1:N), r1R(1:N),
     &       q1R(1:N), thL(1:N), thR(1:N), kap(1:N), dx, dy, qp2, gstar,
     &       SIGMA_HALF, .true., b1L(1:N), c1L(1:N), wL(1:N), b1R(1:N),
     &       c1R(1:N), wR(1:N), ws(1:N))
        enddo
        call cpu_time(t1)
        t_on = t1 - t0

        call cpu_time(t0)
        do irep = 1, nrep
          call face_weights_n2_ref(N, z_wL(0:N), z_wR(0:N), z_rL(1:N),
     &       z_rR(1:N), HzL(1:N), HzR(1:N), hqL(1:N), hqR(1:N),
     &       gamL(1:N), gamR(1:N), r1L(1:N), q1L(1:N), r1R(1:N),
     &       q1R(1:N), thL(1:N), thR(1:N), kap(1:N), dx, dy, qp2, gstar,
     &       SIGMA_HALF, .true., b1L0(1:N), c1L0(1:N), wL0(1:N),
     &       b1R0(1:N), c1R0(1:N), wR0(1:N), ws0(1:N))
        enddo
        call cpu_time(t1)
        t_n2 = t1 - t0
        write(*,'(A,I3,A,F7.3,A,F7.3,A,F5.2,A)')
     &     'BENCH SPLIT_EOS+ML N=', N,
     &     ': O(N)=', t_on, 's  O(N^2)=', t_n2,
     &     's  speedup=', t_n2/max(t_on,1.e-9), 'x'
      enddo

      contains
      subroutine face_weights_n2_ref(N, z_wL, z_wR, z_rL, z_rR,
     &   HzL, HzR, hqL, hqR, gamL, gamR, r1L, q1L, r1R, q1R,
     &   thL, thR, kap_f, dx_f, dy_f, qp2, gstar, sigma_rule, use_sfb,
     &   b1L, c1L, wL, b1R, c1R, wR, w_sig)
      implicit none
      integer, intent(in)  :: N, sigma_rule
      logical, intent(in)  :: use_sfb
      real,    intent(in)  :: z_wL(0:N), z_wR(0:N), z_rL(N), z_rR(N)
      real,    intent(in)  :: HzL(N), HzR(N), hqL(N), hqR(N)
      real,    intent(in)  :: gamL(N), gamR(N)
      real,    intent(in)  :: r1L(N), q1L(N), r1R(N), q1R(N)
      real,    intent(in)  :: thL(N), thR(N), kap_f(N)
      real,    intent(in)  :: dx_f, dy_f, qp2, gstar
      integer, intent(out) :: b1L(N), b1R(N)
      real,    intent(out) :: c1L(N), wL(N), c1R(N), wR(N), w_sig(N)
      integer :: k, m, mh, iL, iR, nn, idx, okL(N), okR(N)
      integer :: nd_col(2*N), nd_k(2*N)
      real    :: Mmat(N,N), f(N), omL(N), omR(N)
      real    :: zlL(N), ztL(N), zbL(N), zlR(N), ztR(N), zbR(N)
      real    :: zLt(2*N), zLb(2*N), zRt(2*N), zRb(2*N)
      real    :: dm, den, cl, cu, th_h, hL, hR, he, h_out, d_o, d_in
      real    :: h_rec, slp, al, om_eff, kap_p, s_w, chiL, chiR, t_m
      real    :: fac_geom
      logical :: take_L

      do m = 1, N
        do k = 1, N
          dm = -0.5*(z_rL(k) + z_rR(m))
          Mmat(k,m) = (r1R(m) - r1L(k))
     &              + (q1R(m) - q1L(k))*dm*(1. - qp2*dm)
        enddo
      enddo
      do k = 1, N
        okL(k) = 0; b1L(k) = 1; c1L(k) = 0.5; wL(k) = 0.
        do m = 1, N; f(m) = Mmat(k,m); enddo
        do m = N-1, 1, -1; if (f(m) < f(m+1)) f(m) = f(m+1); enddo
        if (f(1) >= 0. .and. f(N) <= 0.) then
          okL(k) = 1; m = 1
          do while (m < N-1 .and. f(m+1) > 0.); m = m + 1; enddo
          den = f(m) - f(m+1)
          if (den > 0.) then; cu = min(max(f(m)/den, 0.), 1.)
          else; cu = 0.5; endif
          cl = 1. - cu; b1L(k) = m; c1L(k) = cl
          zlL(k) = cl*z_rR(m) + cu*z_rR(m+1)
          if (f(m+1) == 0.) then; zbL(k) = z_rR(m+1)
          else; zbL(k) = zlL(k); endif
          mh = N
          do while (mh > 2 .and. f(mh-1) < 0.); mh = mh - 1; enddo
          if (f(mh-1) == 0.) then; ztL(k) = z_rR(mh-1)
          else
            den = f(mh-1) - f(mh)
            if (den > 0.) then
              th_h = -f(mh)/den
              ztL(k) = z_rR(mh) - th_h*(z_rR(mh) - z_rR(mh-1))
            else; ztL(k) = z_rR(mh); endif
          endif
        endif
      enddo
      do k = 1, N
        okR(k) = 0; b1R(k) = 1; c1R(k) = 0.5; wR(k) = 0.
        do m = 1, N; f(m) = -Mmat(m,k); enddo
        do m = N-1, 1, -1; if (f(m) < f(m+1)) f(m) = f(m+1); enddo
        if (f(1) >= 0. .and. f(N) <= 0.) then
          okR(k) = 1; m = 1
          do while (m < N-1 .and. f(m+1) > 0.); m = m + 1; enddo
          den = f(m) - f(m+1)
          if (den > 0.) then; cu = min(max(f(m)/den, 0.), 1.)
          else; cu = 0.5; endif
          cl = 1. - cu; b1R(k) = m; c1R(k) = cl
          zlR(k) = cl*z_rL(m) + cu*z_rL(m+1)
          if (f(m+1) == 0.) then; zbR(k) = z_rL(m+1)
          else; zbR(k) = zlR(k); endif
          mh = N
          do while (mh > 2 .and. f(mh-1) < 0.); mh = mh - 1; enddo
          if (f(mh-1) == 0.) then; ztR(k) = z_rL(mh-1)
          else
            den = f(mh-1) - f(mh)
            if (den > 0.) then
              th_h = -f(mh)/den
              ztR(k) = z_rL(mh) - th_h*(z_rL(mh) - z_rL(mh-1))
            else; ztR(k) = z_rL(mh); endif
          endif
        endif
      enddo
      nn = 0; iL = N; iR = N
      do while (iL >= 1 .or. iR >= 1)
        do while (iL >= 1); if (okL(iL) == 1) exit; iL = iL - 1; enddo
        do while (iR >= 1); if (okR(iR) == 1) exit; iR = iR - 1; enddo
        if (iL < 1 .and. iR < 1) exit
        if (iR < 1) then; take_L = .true.
        elseif (iL < 1) then; take_L = .false.
        else; take_L = (Mmat(iL, iR) >= 0.); endif
        nn = nn + 1
        if (take_L) then
          nd_col(nn)=1; nd_k(nn)=iL; zLt(nn)=z_rL(iL); zLb(nn)=z_rL(iL)
          zRt(nn)=ztL(iL); zRb(nn)=zbL(iL); iL = iL - 1
        else
          nd_col(nn)=2; nd_k(nn)=iR; zLt(nn)=ztR(iR); zLb(nn)=zbR(iR)
          zRt(nn)=z_rR(iR); zRb(nn)=z_rR(iR); iR = iR - 1
        endif
      enddo
      omL = 0.; omR = 0.
      do idx = 1, nn-1
        hL = max(zLb(idx) - zLt(idx+1), 0.)
        hR = max(zRb(idx) - zRt(idx+1), 0.)
        if (hL > 0. .and. hR > 0.) then
          he = 2.*hL*hR/(hL+hR)
          if (nd_col(idx) == 1) then
            omL(nd_k(idx)) = omL(nd_k(idx)) + 0.5*he
          else
            omR(nd_k(idx)) = omR(nd_k(idx)) + 0.5*he
          endif
          if (nd_col(idx+1) == 1) then
            omL(nd_k(idx+1)) = omL(nd_k(idx+1)) + 0.5*he
          else
            omR(nd_k(idx+1)) = omR(nd_k(idx+1)) + 0.5*he
          endif
        endif
      enddo
      if (nn > 0) then
        if (Mmat(N,N) <= 0.) then
          if (okL(N) == 1) then
            h_out = z_wL(N) - z_rL(N); d_o = z_wR(N) - ztL(N)
            d_in = zbL(N) - z_rR(1); m = b1L(N); cl = c1L(N)
            h_rec = cl*hqR(m) + (1.-cl)*hqR(m+1)
            omL(N) = omL(N) + max(min(h_out, d_o, d_in, h_rec), 0.)
          endif
        else
          if (okR(N) == 1) then
            h_out = z_wR(N) - z_rR(N); d_o = z_wL(N) - ztR(N)
            d_in = zbR(N) - z_rL(1); m = b1R(N); cl = c1R(N)
            h_rec = cl*hqL(m) + (1.-cl)*hqL(m+1)
            omR(N) = omR(N) + max(min(h_out, d_o, d_in, h_rec), 0.)
          endif
        endif
        if (Mmat(1,1) >= 0.) then
          if (okL(1) == 1) then
            h_out = z_rL(1) - z_wL(0); d_o = zbL(1) - z_wR(0)
            d_in = z_rR(N) - ztL(1); m = b1L(1); cl = c1L(1)
            h_rec = cl*hqR(m) + (1.-cl)*hqR(m+1)
            omL(1) = omL(1) + max(min(h_out, d_o, d_in, h_rec), 0.)
          endif
        else
          if (okR(1) == 1) then
            h_out = z_rR(1) - z_wR(0); d_o = zbR(1) - z_wL(0)
            d_in = z_rL(N) - ztR(1); m = b1R(1); cl = c1R(1)
            h_rec = cl*hqL(m) + (1.-cl)*hqL(m+1)
            omR(1) = omR(1) + max(min(h_out, d_o, d_in, h_rec), 0.)
          endif
        endif
      endif
      fac_geom = dy_f / dx_f
      do k = 1, N
        if (okL(k) == 1 .and. omL(k) > 0.) then
          m = b1L(k); cl = c1L(k); cu = 1. - cl
          slp = (zlL(k) - z_rL(k))/dx_f; al = 1./(1. + slp*slp)
          om_eff = omL(k)*0.5*(gamL(k) + cl*gamR(m) + cu*gamR(m+1))
          kap_p = 0.5*(kap_f(k) + cl*kap_f(m) + cu*kap_f(m+1))
          wL(k) = kap_p*al*om_eff*fac_geom
          if (gstar > 0.) wL(k) = wL(k)*thL(k)*(cl*thR(m)+cu*thR(m+1))
        endif
        if (okR(k) == 1 .and. omR(k) > 0.) then
          m = b1R(k); cl = c1R(k); cu = 1. - cl
          slp = (zlR(k) - z_rR(k))/dx_f; al = 1./(1. + slp*slp)
          om_eff = omR(k)*0.5*(gamR(k) + cl*gamL(m) + cu*gamL(m+1))
          kap_p = 0.5*(kap_f(k) + cl*kap_f(m) + cu*kap_f(m+1))
          wR(k) = kap_p*al*om_eff*fac_geom
          if (gstar > 0.) wR(k) = wR(k)*thR(k)*(cl*thL(m)+cu*thL(m+1))
        endif
      enddo
      if (gstar > 0.) then
        do k = 1, N
          if (sigma_rule == SIGMA_BILINEAR) then
            s_w = 1. - thL(k)*thR(k)
          elseif (sigma_rule == SIGMA_HALF) then
            s_w = 1. - 0.5*(thL(k)*thL(k) + thR(k)*thR(k))
          else
            t_m = max(thL(k), thR(k)); s_w = 1. - t_m*t_m
          endif
          if (use_sfb) then
            chiL = min(max(Mmat(k,N)/(gstar*HzL(k)), 0.), 1.)
            chiR = min(max((-Mmat(N,k))/(gstar*HzR(k)), 0.), 1.)
            s_w  = s_w + (1. - s_w)*0.5*(chiL + chiR)
          endif
          w_sig(k) = s_w*kap_f(k)*0.5*(HzL(k)+HzR(k))*fac_geom
        enddo
      else
        w_sig = 0.
      endif
      end subroutine face_weights_n2_ref
      end program bench_on
