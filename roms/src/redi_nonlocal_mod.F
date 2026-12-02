      module redi_nonlocal_mod
!
! Nonlocal neutral (exact-Redi) column-pair diffusion kernel (L_x + L_y).
! Implements the exact midpoint-depth SPLIT_EOS neutral matching, merged-node
! harmonic trapezoid thickness, v4 receiving-capped end term, symmetric kappa
! and grid-calibration (Hz/hq) means, stratification blend (N1a), and optional
! half-budget surface-only outcrop fallback.
!
! Spec: Isoneutral_Redi.md Sections 9.3-9.9.
! Python oracle: Work/REDI_NONLOCAL/proto3d/{redi3d.py,eos_nonlin.py}.
!
      implicit none

      integer, parameter :: SIGMA_BILINEAR = 1
      integer, parameter :: SIGMA_HALF     = 2
      integer, parameter :: SIGMA_MAX      = 3

      contains

!=======================================================================
      subroutine nonlocal_col_geom(N, z_w, z_r, Hz, r1, q1, qp2,
     &                             gstar, hq, gam, th)
! Compute per-column quadrature thickness hq, calibration gam = Hz/hq,
! and stratification confidence th in [0, 1] using SPLIT_EOS adiabatic
! vertical density gradients. If gstar <= 0, th = 1 everywhere.
      implicit none
      integer, intent(in)  :: N
      real,    intent(in)  :: z_w(0:N), z_r(N), Hz(N), r1(N), q1(N)
      real,    intent(in)  :: qp2, gstar
      real,    intent(out) :: hq(N), gam(N), th(N)

      integer :: k
      real    :: dm, dr_ad, dzr, phi(N-1)

      if (N < 2) then
        hq(1)  = Hz(1)
        gam(1) = 1.
        th(1)  = 1.
        return
      endif

      hq(1) = 0.5*(z_r(2) - z_r(1)) + (z_r(1) - z_w(0))
      do k = 2, N-1
        hq(k) = 0.5*(z_r(k+1) - z_r(k-1))
      enddo
      hq(N) = 0.5*(z_r(N) - z_r(N-1)) + (z_w(N) - z_r(N))

      do k = 1, N
        gam(k) = Hz(k) / hq(k)
      enddo

      if (gstar <= 0.) then
        do k = 1, N
          th(k) = 1.
        enddo
      else
        do k = 1, N-1
          dzr   = z_r(k+1) - z_r(k)
          dm    = -0.5*(z_r(k) + z_r(k+1))
          dr_ad = (r1(k) - r1(k+1))
     &          + (q1(k) - q1(k+1)) * dm * (1. - qp2*dm)
          phi(k) = min(max(dr_ad / (dzr * gstar), 0.), 1.)
        enddo
        th(1) = phi(1)
        do k = 2, N-1
          th(k) = min(phi(k-1), phi(k))
        enddo
        th(N) = phi(N-1)
      endif
      end subroutine nonlocal_col_geom

!=======================================================================
      subroutine nonlocal_search_dir(N, z_rA, r1A, q1A, z_rB, r1B, q1B,
     &   qp2, okA, b1A, c1A, zlA, ztA, zbA)
! Exact O(N) neutral-matching search from launch column A into target
! column B using midpoint-depth SPLIT_EOS comparison:
!   M(k, m) = (r1B(m) - r1A(k)) + (q1B(m) - q1A(k))*dm*(1 - qp2*dm)
!   dm = -0.5*(z_rA(k) + z_rB(m))
! Produces bit-identical brackets and open-interval depths to the full
! suffix-max f(m) = max_{j >= m} M(k, j), using an exact analytic
! monotonicity certificate and sparse uncertain-point suffix max.
      implicit none
      integer, intent(in)  :: N
      real,    intent(in)  :: z_rA(N), r1A(N), q1A(N)
      real,    intent(in)  :: z_rB(N), r1B(N), q1B(N), qp2
      integer, intent(out) :: okA(N), b1A(N)
      real,    intent(out) :: c1A(N), zlA(N), ztA(N), zbA(N)

      integer :: k, m, mh, j, nb, m_ptr, mh_ptr
      integer :: b_idx(N), next_bad(N)
      real    :: bmax(N), r1mB(N)
      real    :: q1A_min, q1A_max, q1B_min, q1B_max
      real    :: d_lo, d_hi, P_lo, P_hi, dP_hi, dqB, lb
      real    :: r1_bmax, q1_bmin, q1_bmax, z_bmin, z_bmax
      real    :: d_blo, d_bhi, P_blo, P_bhi, qlo, qhi, M_b_ub
      real    :: v1, v2, fm, fmp, fmh, fmhm, den, cu, cl, th_h, dm
      logical :: lin_eos, fast_ok

      q1A_min = q1A(1)
      q1A_max = q1A(1)
      q1B_min = q1B(1)
      q1B_max = q1B(1)
      do k = 2, N
        if (q1A(k) < q1A_min) q1A_min = q1A(k)
        if (q1A(k) > q1A_max) q1A_max = q1A(k)
        if (q1B(k) < q1B_min) q1B_min = q1B(k)
        if (q1B(k) > q1B_max) q1B_max = q1B(k)
      enddo
      lin_eos = (q1A_min == 0. .and. q1A_max == 0. .and.
     &           q1B_min == 0. .and. q1B_max == 0.)

! --- Pure O(N) path for linear EOS (exact for arbitrary inversions) ---
      if (lin_eos) then
        r1mB(N) = r1B(N)
        do m = N-1, 1, -1
          r1mB(m) = max(r1B(m), r1mB(m+1))
        enddo
        m_ptr  = 1
        mh_ptr = 2
        do k = 1, N
          okA(k) = 0
          b1A(k) = 1
          c1A(k) = 0.5
          if (r1mB(1) >= r1A(k) .and. r1mB(N) <= r1A(k)) then
            okA(k) = 1
            m = m_ptr
            do while (m > 1 .and. r1mB(m) <= r1A(k))
              m = m - 1
            enddo
            do while (m < N-1 .and. r1mB(m+1) > r1A(k))
              m = m + 1
            enddo
            m_ptr = m
            fm  = r1mB(m)   - r1A(k)
            fmp = r1mB(m+1) - r1A(k)
            den = fm - fmp
            if (den > 0.) then
              cu = min(max(fm / den, 0.), 1.)
            else
              cu = 0.5
            endif
            cl = 1. - cu
            b1A(k) = m
            c1A(k) = cl
            zlA(k) = cl*z_rB(m) + cu*z_rB(m+1)
            if (fmp == 0.) then
              zbA(k) = z_rB(m+1)
            else
              zbA(k) = zlA(k)
            endif
            mh = max(mh_ptr, m + 1)
            if (mh > N) mh = N
            do while (mh > 2 .and. r1mB(mh-1) < r1A(k))
              mh = mh - 1
            enddo
            do while (mh < N .and. r1mB(mh) >= r1A(k))
              mh = mh + 1
            enddo
            mh_ptr = mh
            fmhm = r1mB(mh-1) - r1A(k)
            fmh  = r1mB(mh)   - r1A(k)
            if (fmhm == 0.) then
              ztA(k) = z_rB(mh-1)
            else
              den = fmhm - fmh
              if (den > 0.) then
                th_h = -fmh / den
                ztA(k) = z_rB(mh) - th_h*(z_rB(mh) - z_rB(mh-1))
              else
                ztA(k) = z_rB(mh)
              endif
            endif
          endif
        enddo
        return
      endif

! --- General SPLIT_EOS O(N) path with exact monotonicity certificate ---
! Identify interfaces m in 1..N-1 where M(k,m) >= M(k,m+1) is NOT
! analytically guaranteed for all k. Any local maximum of M(k,.) for
! j > m can only lie in b_idx(1..nb).
      nb = 0
      do m = 1, N-1
        d_lo = -0.5*(z_rA(N) + z_rB(m+1))
        d_hi = -0.5*(z_rA(1) + z_rB(m+1))
        if (1. - 2.*qp2*d_hi > 0.) then
          P_lo  = d_lo*(1. - qp2*d_lo)
          P_hi  = d_hi*(1. - qp2*d_hi)
          dqB   = q1B(m) - q1B(m+1)
          dP_hi = 0.5*(z_rB(m+1) - z_rB(m))
     &          * max(1. - 2.*qp2*d_lo, 0.)
          lb = (r1B(m) - r1B(m+1))
     &       + min(dqB*P_lo, dqB*P_hi)
     &       + min(0., (q1B(m) - q1A_max)*dP_hi)
        else
          lb = -1.
        endif
        if (lb < 0.) then
          nb = nb + 1
          b_idx(nb) = m + 1
        endif
      enddo

! next_bad(m) = smallest j in 1..nb such that b_idx(j) > m (0 if none)
      j = nb
      do m = N, 1, -1
        do while (j >= 1)
          if (b_idx(j) <= m) exit
          j = j - 1
        enddo
        if (j < nb) then
          next_bad(m) = j + 1
        else
          next_bad(m) = 0
        endif
      enddo

      if (nb > 0) then
        r1_bmax = r1B(b_idx(1))
        q1_bmin = q1B(b_idx(1))
        q1_bmax = q1B(b_idx(1))
        z_bmin  = z_rB(b_idx(1))
        z_bmax  = z_rB(b_idx(nb))
        do j = 2, nb
          m = b_idx(j)
          if (r1B(m) > r1_bmax) r1_bmax = r1B(m)
          if (q1B(m) < q1_bmin) q1_bmin = q1B(m)
          if (q1B(m) > q1_bmax) q1_bmax = q1B(m)
        enddo
      endif

      m_ptr = 1
      do k = 1, N
        okA(k) = 0
        b1A(k) = 1
        c1A(k) = 0.5

! Fast reject: if M(k, N) > 0, then f(N) > 0 so unmatched
        dm = -0.5*(z_rA(k) + z_rB(N))
        v2 = (r1B(N) - r1A(k)) + (q1B(N) - q1A(k))*dm*(1. - qp2*dm)
        if (v2 > 0.) cycle

! Exact upper bound M_b_ub on M(k, p) over all p in b_idx(1..nb)
        if (nb > 0) then
          d_blo = -0.5*(z_rA(k) + z_bmax)
          d_bhi = -0.5*(z_rA(k) + z_bmin)
          if (1. - 2.*qp2*d_bhi > 0.) then
            P_blo  = d_blo*(1. - qp2*d_blo)
            P_bhi  = d_bhi*(1. - qp2*d_bhi)
            qlo    = q1_bmin - q1A(k)
            qhi    = q1_bmax - q1A(k)
            M_b_ub = (r1_bmax - r1A(k))
     &             + max(qlo*P_blo, qlo*P_bhi, qhi*P_blo, qhi*P_bhi)
     &             + 1.e-13*(abs(r1_bmax) + abs(r1A(k)) + 1.)
          else
            M_b_ub = 1.e30
          endif
        else
          M_b_ub = -1.e30
        endif

! Fast O(1)-amortized monotone path when nb == 0 or interior cell k
! sits well below uncertain upper layers (M_b_ub < M(k, m+1))
        fast_ok = .false.
        if (nb == 0 .or. M_b_ub < 0.) then
          m = m_ptr
          dm = -0.5*(z_rA(k) + z_rB(m))
          v1 = (r1B(m) - r1A(k)) + (q1B(m) - q1A(k))*dm*(1. - qp2*dm)
          do while (m > 1 .and. v1 <= 0.)
            m  = m - 1
            dm = -0.5*(z_rA(k) + z_rB(m))
            v1 = (r1B(m) - r1A(k)) + (q1B(m) - q1A(k))*dm*(1. - qp2*dm)
          enddo
          if (v1 < 0.) then
            if (nb == 0 .or. M_b_ub < 0.) cycle
          else
            dm = -0.5*(z_rA(k) + z_rB(m+1))
            v2 = (r1B(m+1) - r1A(k))
     &         + (q1B(m+1) - q1A(k))*dm*(1. - qp2*dm)
            do while (m < N-1 .and. v2 > 0.)
              m  = m + 1
              v1 = v2
              dm = -0.5*(z_rA(k) + z_rB(m+1))
              v2 = (r1B(m+1) - r1A(k))
     &           + (q1B(m+1) - q1A(k))*dm*(1. - qp2*dm)
            enddo
            if ((v1 > 0. .or. (m == 1 .and. v1 >= 0.))
     &          .and. v2 < 0.
     &          .and. (nb == 0 .or. M_b_ub < v2)) then
              fast_ok = .true.
              m_ptr   = m
              okA(k)  = 1
              den     = v1 - v2
              cu      = min(max(v1 / den, 0.), 1.)
              cl      = 1. - cu
              b1A(k)  = m
              c1A(k)  = cl
              zlA(k)  = cl*z_rB(m) + cu*z_rB(m+1)
              zbA(k)  = zlA(k)
              if (v1 == 0.) then
                ztA(k) = z_rB(m)
              else
                th_h   = -v2 / den
                ztA(k) = z_rB(m+1) - th_h*(z_rB(m+1) - z_rB(m))
              endif
            endif
          endif
        endif
        if (fast_ok) cycle

! Exact general path (exact tie, or k overlaps uncertain band b_idx):
! Precompute suffix max ONLY over the nb uncertain points b_idx(1..nb).
        if (nb > 0) then
          m = b_idx(nb)
          dm = -0.5*(z_rA(k) + z_rB(m))
          bmax(nb) = (r1B(m) - r1A(k))
     &             + (q1B(m) - q1A(k))*dm*(1. - qp2*dm)
          do j = nb-1, 1, -1
            m  = b_idx(j)
            dm = -0.5*(z_rA(k) + z_rB(m))
            v1 = (r1B(m) - r1A(k))
     &         + (q1B(m) - q1A(k))*dm*(1. - qp2*dm)
            bmax(j) = max(v1, bmax(j+1))
          enddo
        endif

! Check f(1) >= 0 (we already know f(N) = M(k,N) <= 0)
        dm = -0.5*(z_rA(k) + z_rB(1))
        v1 = (r1B(1) - r1A(k)) + (q1B(1) - q1A(k))*dm*(1. - qp2*dm)
        if (next_bad(1) > 0) v1 = max(v1, bmax(next_bad(1)))
        if (v1 < 0.) cycle

        okA(k) = 1
! Two-pointer scan on exact non-increasing f(m)
        m = m_ptr
        dm = -0.5*(z_rA(k) + z_rB(m))
        fm = (r1B(m) - r1A(k)) + (q1B(m) - q1A(k))*dm*(1. - qp2*dm)
        if (next_bad(m) > 0) fm = max(fm, bmax(next_bad(m)))
        do while (m > 1 .and. fm <= 0.)
          m  = m - 1
          dm = -0.5*(z_rA(k) + z_rB(m))
          fm = (r1B(m) - r1A(k)) + (q1B(m) - q1A(k))*dm*(1. - qp2*dm)
          if (next_bad(m) > 0) fm = max(fm, bmax(next_bad(m)))
        enddo
        dm  = -0.5*(z_rA(k) + z_rB(m+1))
        fmp = (r1B(m+1) - r1A(k))
     &      + (q1B(m+1) - q1A(k))*dm*(1. - qp2*dm)
        if (next_bad(m+1) > 0) fmp = max(fmp, bmax(next_bad(m+1)))
        do while (m < N-1 .and. fmp > 0.)
          m   = m + 1
          fm  = fmp
          dm  = -0.5*(z_rA(k) + z_rB(m+1))
          fmp = (r1B(m+1) - r1A(k))
     &        + (q1B(m+1) - q1A(k))*dm*(1. - qp2*dm)
          if (next_bad(m+1) > 0) fmp = max(fmp, bmax(next_bad(m+1)))
        enddo
        m_ptr = m

        den = fm - fmp
        if (den > 0.) then
          cu = min(max(fm / den, 0.), 1.)
        else
          cu = 0.5
        endif
        cl = 1. - cu
        b1A(k) = m
        c1A(k) = cl
        zlA(k) = cl*z_rB(m) + cu*z_rB(m+1)
        if (fmp == 0.) then
          zbA(k) = z_rB(m+1)
        else
          zbA(k) = zlA(k)
        endif

! Find mh = smallest index in 2..N with f(mh-1) >= 0 and (mh==N or f(mh) < 0)
        mh   = m + 1
        fmhm = fm
        fmh  = fmp
        do while (mh < N .and. fmh >= 0.)
          mh   = mh + 1
          fmhm = fmh
          dm   = -0.5*(z_rA(k) + z_rB(mh))
          fmh  = (r1B(mh) - r1A(k))
     &         + (q1B(mh) - q1A(k))*dm*(1. - qp2*dm)
          if (next_bad(mh) > 0) fmh = max(fmh, bmax(next_bad(mh)))
        enddo
        if (fmhm == 0.) then
          ztA(k) = z_rB(mh-1)
        else
          den = fmhm - fmh
          if (den > 0.) then
            th_h   = -fmh / den
            ztA(k) = z_rB(mh) - th_h*(z_rB(mh) - z_rB(mh-1))
          else
            ztA(k) = z_rB(mh)
          endif
        endif
      enddo
      end subroutine nonlocal_search_dir

!=======================================================================
      subroutine nonlocal_face_weights(N, z_wL, z_wR, z_rL, z_rR,
     &   HzL, HzR, hqL, hqR, gamL, gamR, r1L, q1L, r1R, q1R,
     &   thL, thR, kap_f, dx_f, dy_f, qp2, gstar, sigma_rule, use_sfb,
     &   b1L, c1L, wL, b1R, c1R, wR, w_sig)
! Compute exact neutral path brackets, interpolation weights, and
! integrated face conductances (m^3 / s^{1/2}) for one wet column pair.
! Uses O(N) neutral-matching searches (no N x N matrix allocation).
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

      integer :: k, m, iL, iR, nn, idx
      integer :: okL(N), okR(N)
      integer :: nd_col(2*N), nd_k(2*N)
      real    :: zlL(N), ztL(N), zbL(N), zlR(N), ztR(N), zbR(N)
      real    :: zLt(2*N), zLb(2*N), zRt(2*N), zRb(2*N)
      real    :: omL(N), omR(N)
      real    :: dm, Mval, cl, cu, hL, hR, he
      real    :: h_out, d_o, d_in, h_rec, slp, al, om_eff, kap_p
      real    :: s_w, chiL, chiR, t_m, fac_geom
      logical :: take_L

! 1. Exact O(N) neutral searches L -> R and R -> L
      call nonlocal_search_dir(N, z_rL, r1L, q1L, z_rR, r1R, q1R, qp2,
     &                         okL, b1L, c1L, zlL, ztL, zbL)
      call nonlocal_search_dir(N, z_rR, r1R, q1R, z_rL, r1L, q1L, qp2,
     &                         okR, b1R, c1R, zlR, ztR, zbR)

      do k = 1, N
        wL(k) = 0.
        wR(k) = 0.
      enddo

! 2. Two-pointer merge of matched nodes from lightest (top) to densest
      nn = 0
      iL = N
      iR = N
      do while (iL >= 1 .or. iR >= 1)
        do while (iL >= 1)
          if (okL(iL) == 1) exit
          iL = iL - 1
        enddo
        do while (iR >= 1)
          if (okR(iR) == 1) exit
          iR = iR - 1
        enddo
        if (iL < 1 .and. iR < 1) exit
        if (iR < 1) then
          take_L = .true.
        elseif (iL < 1) then
          take_L = .false.
        else
          dm   = -0.5*(z_rL(iL) + z_rR(iR))
          Mval = (r1R(iR) - r1L(iL))
     &         + (q1R(iR) - q1L(iL))*dm*(1. - qp2*dm)
          take_L = (Mval >= 0.)
        endif
        nn = nn + 1
        if (take_L) then
          nd_col(nn) = 1
          nd_k(nn)   = iL
          zLt(nn)    = z_rL(iL)
          zLb(nn)    = z_rL(iL)
          zRt(nn)    = ztL(iL)
          zRb(nn)    = zbL(iL)
          iL = iL - 1
        else
          nd_col(nn) = 2
          nd_k(nn)   = iR
          zLt(nn)    = ztR(iR)
          zLb(nn)    = zbR(iR)
          zRt(nn)    = z_rR(iR)
          zRb(nn)    = z_rR(iR)
          iR = iR - 1
        endif
      enddo

! 3. Merged-node trapezoid thickness omega (harmonic mean per sublayer)
      do k = 1, N
        omL(k) = 0.
        omR(k) = 0.
      enddo
      do idx = 1, nn-1
        hL = max(zLb(idx) - zLt(idx+1), 0.)
        hR = max(zRb(idx) - zRt(idx+1), 0.)
        if (hL > 0. .and. hR > 0.) then
          he = 2.*hL*hR / (hL + hR)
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

! 4. v4 receiving-capped end terms (top = denser top, bot = lighter bot)
      if (nn > 0) then
        dm   = -0.5*(z_rL(N) + z_rR(N))
        Mval = (r1R(N) - r1L(N))
     &       + (q1R(N) - q1L(N))*dm*(1. - qp2*dm)
        if (Mval <= 0.) then
          if (okL(N) == 1) then
            h_out = z_wL(N) - z_rL(N)
            d_o   = z_wR(N) - ztL(N)
            d_in  = zbL(N)  - z_rR(1)
            m     = b1L(N)
            cl    = c1L(N)
            h_rec = cl*hqR(m) + (1. - cl)*hqR(m+1)
            omL(N) = omL(N) + max(min(h_out, d_o, d_in, h_rec), 0.)
          endif
        else
          if (okR(N) == 1) then
            h_out = z_wR(N) - z_rR(N)
            d_o   = z_wL(N) - ztR(N)
            d_in  = zbR(N)  - z_rL(1)
            m     = b1R(N)
            cl    = c1R(N)
            h_rec = cl*hqL(m) + (1. - cl)*hqL(m+1)
            omR(N) = omR(N) + max(min(h_out, d_o, d_in, h_rec), 0.)
          endif
        endif

        dm   = -0.5*(z_rL(1) + z_rR(1))
        Mval = (r1R(1) - r1L(1))
     &       + (q1R(1) - q1L(1))*dm*(1. - qp2*dm)
        if (Mval >= 0.) then
          if (okL(1) == 1) then
            h_out = z_rL(1) - z_wL(0)
            d_o   = zbL(1)  - z_wR(0)
            d_in  = z_rR(N) - ztL(1)
            m     = b1L(1)
            cl    = c1L(1)
            h_rec = cl*hqR(m) + (1. - cl)*hqR(m+1)
            omL(1) = omL(1) + max(min(h_out, d_o, d_in, h_rec), 0.)
          endif
        else
          if (okR(1) == 1) then
            h_out = z_rR(1) - z_wR(0)
            d_o   = zbR(1)  - z_wL(0)
            d_in  = z_rL(N) - ztR(1)
            m     = b1R(1)
            cl    = c1R(1)
            h_rec = cl*hqL(m) + (1. - cl)*hqL(m+1)
            omR(1) = omR(1) + max(min(h_out, d_o, d_in, h_rec), 0.)
          endif
        endif
      endif

! 5. Assemble path conductances wL, wR (scaled by dy_f / dx_f)
      fac_geom = dy_f / dx_f
      do k = 1, N
        if (okL(k) == 1 .and. omL(k) > 0.) then
          m      = b1L(k)
          cl     = c1L(k)
          cu     = 1. - cl
          slp    = (zlL(k) - z_rL(k)) / dx_f
          al     = 1. / (1. + slp*slp)
          om_eff = omL(k)*0.5*(gamL(k) + cl*gamR(m) + cu*gamR(m+1))
          kap_p  = 0.5*(kap_f(k) + cl*kap_f(m) + cu*kap_f(m+1))
          wL(k)  = kap_p * al * om_eff * fac_geom
          if (gstar > 0.) then
            wL(k) = wL(k) * thL(k) * (cl*thR(m) + cu*thR(m+1))
          endif
        endif

        if (okR(k) == 1 .and. omR(k) > 0.) then
          m      = b1R(k)
          cl     = c1R(k)
          cu     = 1. - cl
          slp    = (zlR(k) - z_rR(k)) / dx_f
          al     = 1. / (1. + slp*slp)
          om_eff = omR(k)*0.5*(gamR(k) + cl*gamL(m) + cu*gamL(m+1))
          kap_p  = 0.5*(kap_f(k) + cl*kap_f(m) + cu*kap_f(m+1))
          wR(k)  = kap_p * al * om_eff * fac_geom
          if (gstar > 0.) then
            wR(k) = wR(k) * thR(k) * (cl*thL(m) + cu*thL(m+1))
          endif
        endif
      enddo

! 6. Along-sigma complement (when gstar > 0) + optional surface fallback
      if (gstar > 0.) then
        do k = 1, N
          if (sigma_rule == SIGMA_BILINEAR) then
            s_w = 1. - thL(k)*thR(k)
          elseif (sigma_rule == SIGMA_HALF) then
            s_w = 1. - 0.5*(thL(k)*thL(k) + thR(k)*thR(k))
          else
            t_m = max(thL(k), thR(k))
            s_w = 1. - t_m*t_m
          endif
          if (use_sfb) then
            dm   = -0.5*(z_rL(k) + z_rR(N))
            Mval = (r1R(N) - r1L(k))
     &           + (q1R(N) - q1L(k))*dm*(1. - qp2*dm)
            chiL = min(max(Mval / (gstar*HzL(k)), 0.), 1.)
            dm   = -0.5*(z_rL(N) + z_rR(k))
            Mval = (r1L(N) - r1R(k))
     &           + (q1L(N) - q1R(k))*dm*(1. - qp2*dm)
            chiR = min(max(Mval / (gstar*HzR(k)), 0.), 1.)
            s_w  = s_w + (1. - s_w) * 0.5 * (chiL + chiR)
          endif
          w_sig(k) = s_w * kap_f(k) * 0.5*(HzL(k) + HzR(k)) * fac_geom
        enddo
      else
        do k = 1, N
          w_sig(k) = 0.
        enddo
      endif
      end subroutine nonlocal_face_weights

!=======================================================================
      subroutine nonlocal_face_apply(N, b1L, c1L, wL, b1R, c1R, wR,
     &                               w_sig, TL, TR, tendL, tendR)
! Apply precomputed face weights symmetrically to tracer columns TL, TR,
! accumulating integrated tendencies (Q T) into tendL and tendR.
      implicit none
      integer, intent(in)    :: N, b1L(N), b1R(N)
      real,    intent(in)    :: c1L(N), wL(N), c1R(N), wR(N), w_sig(N)
      real,    intent(in)    :: TL(N), TR(N)
      real,    intent(inout) :: tendL(N), tendR(N)

      integer :: k, m
      real    :: cl, cu, flx

      do k = 1, N
        if (wL(k) > 0.) then
          m   = b1L(k)
          cl  = c1L(k)
          cu  = 1. - cl
          flx = wL(k) * (cl*TR(m) + cu*TR(m+1) - TL(k))
          tendL(k)   = tendL(k)   + flx
          tendR(m)   = tendR(m)   - cl*flx
          tendR(m+1) = tendR(m+1) - cu*flx
        endif

        if (wR(k) > 0.) then
          m   = b1R(k)
          cl  = c1R(k)
          cu  = 1. - cl
          flx = wR(k) * (cl*TL(m) + cu*TL(m+1) - TR(k))
          tendR(k)   = tendR(k)   + flx
          tendL(m)   = tendL(m)   - cl*flx
          tendL(m+1) = tendL(m+1) - cu*flx
        endif

        if (w_sig(k) > 0.) then
          flx = w_sig(k) * (TR(k) - TL(k))
          tendL(k) = tendL(k) + flx
          tendR(k) = tendR(k) - flx
        endif
      enddo
      end subroutine nonlocal_face_apply

      end module redi_nonlocal_mod
