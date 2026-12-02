#include "cppdefs.opt"
#ifdef REDI_NONLOCAL
#ifdef SOLVE3D
#ifndef ADV_ISONEUTRAL
# error "REDI_NONLOCAL requires ADV_ISONEUTRAL to be defined"
#endif

      subroutine step3d_t(tile)
      use param
      use hidden_mpi_vars
      use private_scratch
      implicit none
      integer tile

# include "compute_tile_bounds.h"

      call step3d_t_nonlocal_tile( istr,iend,jstr,jend,
     &                             A2d(1,1), A2d(1,2), A2d(1,3),
     &                             A2d(1,4), A2d(1,1), A2d(1,2),
     &                             A2d(1,3) )
      end

!=======================================================================
      subroutine step3d_t_nonlocal_tile( istr,iend,jstr,jend,
     &                                   WC,FC,CF,DC, FX,FE, wrk1 )
      use param
      use pipe_frc
      use river_frc
      use surf_flux, only: stflx, srflx
      use tracers
#ifdef MARBL
      use marbl_driver, only: marbldrv_column_physics
#endif
      use diagnostics
      use eos_vars
      use grid
      use mixing
      use ocean_vars
      use scalars
      use redi_nonlocal_mod

      implicit none
      integer istr,iend,jstr,jend, i,j,k, itrc, iAkt
      integer imin,imax,jmin,jmax
      integer iclo,ichi,jclo,jchi
      integer iuf_lo1,iuf_hi1,iuf_lo2,iuf_hi2
      integer jvf_lo1,jvf_hi1,jvf_lo2,jvf_hi2
      integer di,dj, sigma_rule
      logical use_sfb
      real    gstar, qp2_use, cff
      real, parameter :: epsil=1.E-33

      real, dimension(PRIVATE_1D_SCRATCH_ARRAY,0:N) :: WC,FC,CF,DC
      real, dimension(PRIVATE_2D_SCRATCH_ARRAY)     :: FX,FE, wrk1

! Tile-local column geometry and precomputed face weights (reused across
! both Laplacian passes and all nt tracers).
      real, allocatable :: z_w_c(:,:,:), z_r_c(:,:,:), Hz_c(:,:,:)
      real, allocatable :: r1_c(:,:,:), q1_c(:,:,:)
      real, allocatable :: hq_c(:,:,:), gam_c(:,:,:), th_c(:,:,:)
      real, allocatable :: T_c(:,:,:), tend1(:,:,:), LapT(:,:,:)

      integer, allocatable :: ub1L(:,:,:), ub1R(:,:,:)
      real,    allocatable :: uc1L(:,:,:), uwL(:,:,:)
      real,    allocatable :: uc1R(:,:,:), uwR(:,:,:), uwS(:,:,:)
      logical, allocatable :: u_act(:,:)

      integer, allocatable :: vb1L(:,:,:), vb1R(:,:,:)
      real,    allocatable :: vc1L(:,:,:), vwL(:,:,:)
      real,    allocatable :: vc1R(:,:,:), vwR(:,:,:), vwS(:,:,:)
      logical, allocatable :: v_act(:,:)

      real :: kap_f(N)

# include "compute_auxiliary_bounds.h"

! Configure blend parameters (defaults from Isoneutral_Redi.md S9.8)
# ifdef REDI_NONLOCAL_GSTAR
      gstar = REDI_NONLOCAL_GSTAR
# else
      gstar = 1.0e-4
# endif
# ifdef REDI_NONLOCAL_SIGMA_BILIN
      sigma_rule = SIGMA_BILINEAR
# elif defined REDI_NONLOCAL_SIGMA_MAX
      sigma_rule = SIGMA_MAX
# else
      sigma_rule = SIGMA_HALF
# endif
# ifdef REDI_NONLOCAL_NO_SFB
      use_sfb = .false.
# else
      use_sfb = .true.
# endif
# ifdef SPLIT_EOS
      qp2_use = qp2
# else
      qp2_use = 0.
# endif

! Exact 2-point Manhattan halo bounds (verified bit-invariant in G3D-4)
# ifndef EW_PERIODIC
      if (WESTERN_EDGE) then
        imin    = istr
        iclo    = istr
        iuf_lo1 = istr + 1
        iuf_lo2 = istr + 1
      else
        imin    = istr - 1
        iclo    = istr - 2
        iuf_lo1 = istr - 1
        iuf_lo2 = istr
      endif
      if (EASTERN_EDGE) then
        imax    = iend
        ichi    = iend
        iuf_hi1 = iend
        iuf_hi2 = iend
      else
        imax    = iend + 1
        ichi    = iend + 2
        iuf_hi1 = iend + 2
        iuf_hi2 = iend + 1
      endif
# else
      imin    = istr - 1
      imax    = iend + 1
      iclo    = istr - 2
      ichi    = iend + 2
      iuf_lo1 = istr - 1
      iuf_hi1 = iend + 2
      iuf_lo2 = istr
      iuf_hi2 = iend + 1
# endif

# ifndef NS_PERIODIC
      if (SOUTHERN_EDGE) then
        jmin    = jstr
        jclo    = jstr
        jvf_lo1 = jstr + 1
        jvf_lo2 = jstr + 1
      else
        jmin    = jstr - 1
        jclo    = jstr - 2
        jvf_lo1 = jstr - 1
        jvf_lo2 = jstr
      endif
      if (NORTHERN_EDGE) then
        jmax    = jend
        jchi    = jend
        jvf_hi1 = jend
        jvf_hi2 = jend
      else
        jmax    = jend + 1
        jchi    = jend + 2
        jvf_hi1 = jend + 2
        jvf_hi2 = jend + 1
      endif
# else
      jmin    = jstr - 1
      jmax    = jend + 1
      jclo    = jstr - 2
      jchi    = jend + 2
      jvf_lo1 = jstr - 1
      jvf_hi1 = jend + 2
      jvf_lo2 = jstr
      jvf_hi2 = jend + 1
# endif

      allocate( z_w_c(0:N, iclo:ichi, jclo:jchi) )
      allocate( z_r_c(  N, iclo:ichi, jclo:jchi) )
      allocate(  Hz_c(  N, iclo:ichi, jclo:jchi) )
      allocate(  r1_c(  N, iclo:ichi, jclo:jchi) )
      allocate(  q1_c(  N, iclo:ichi, jclo:jchi) )
      allocate(  hq_c(  N, iclo:ichi, jclo:jchi) )
      allocate( gam_c(  N, iclo:ichi, jclo:jchi) )
      allocate(  th_c(  N, iclo:ichi, jclo:jchi) )
      allocate(   T_c(  N, iclo:ichi, jclo:jchi) )
      allocate( tend1(  N, iclo:ichi, jclo:jchi) )
      allocate(  LapT(  N, iclo:ichi, jclo:jchi) )

      allocate( ub1L(N, iuf_lo1:iuf_hi1, jmin:jmax) )
      allocate( ub1R(N, iuf_lo1:iuf_hi1, jmin:jmax) )
      allocate( uc1L(N, iuf_lo1:iuf_hi1, jmin:jmax) )
      allocate(  uwL(N, iuf_lo1:iuf_hi1, jmin:jmax) )
      allocate( uc1R(N, iuf_lo1:iuf_hi1, jmin:jmax) )
      allocate(  uwR(N, iuf_lo1:iuf_hi1, jmin:jmax) )
      allocate(  uwS(N, iuf_lo1:iuf_hi1, jmin:jmax) )
      allocate( u_act(  iuf_lo1:iuf_hi1, jmin:jmax) )

      allocate( vb1L(N, imin:imax, jvf_lo1:jvf_hi1) )
      allocate( vb1R(N, imin:imax, jvf_lo1:jvf_hi1) )
      allocate( vc1L(N, imin:imax, jvf_lo1:jvf_hi1) )
      allocate(  vwL(N, imin:imax, jvf_lo1:jvf_hi1) )
      allocate( vc1R(N, imin:imax, jvf_lo1:jvf_hi1) )
      allocate(  vwR(N, imin:imax, jvf_lo1:jvf_hi1) )
      allocate(  vwS(N, imin:imax, jvf_lo1:jvf_hi1) )
      allocate( v_act(  imin:imax, jvf_lo1:jvf_hi1) )

!-----------------------------------------------------------------------
! Step 1: Precompute column geometry & stratification on Manhattan halo
!         (|di| + |dj| <= 2 around interior [istr:iend, jstr:jend]).
!-----------------------------------------------------------------------
      do j = jclo, jchi
        dj = max(jstr - j, 0, j - jend)
        do i = iclo, ichi
          di = max(istr - i, 0, i - iend)
          if (di + dj <= 2) then
# ifdef MASKING
            if (rmask(i,j) > 0.5) then
# endif
              z_w_c(0,i,j) = z_w(i,j,0)
              do k = 1, N
                z_w_c(k,i,j) = z_w(i,j,k)
                z_r_c(k,i,j) = z_r(i,j,k)
                 Hz_c(k,i,j) =  Hz(i,j,k)
# ifdef SPLIT_EOS
                 r1_c(k,i,j) = rho1(i,j,k)
                 q1_c(k,i,j) =  qp1(i,j,k)
# else
                 r1_c(k,i,j) =  rho(i,j,k)
                 q1_c(k,i,j) = 0.
# endif
              enddo
              call nonlocal_col_geom(N, z_w_c(0,i,j), z_r_c(1,i,j),
     &          Hz_c(1,i,j), r1_c(1,i,j), q1_c(1,i,j), qp2_use,
     &          gstar, hq_c(1,i,j), gam_c(1,i,j), th_c(1,i,j))
# ifdef MASKING
            endif
# endif
          endif
        enddo
      enddo

!-----------------------------------------------------------------------
! Step 2: Precompute wet U-face and V-face path weights ONCE per step.
!         U-face (i,j) connects rho-cell (i-1,j) [L] and (i,j) [R].
!         V-face (i,j) connects rho-cell (i,j-1) [L] and (i,j) [R].
!-----------------------------------------------------------------------
      u_act = .false.
      do j = jmin, jmax
        do i = iuf_lo1, iuf_hi1
          if (j < jstr .or. j > jend) then
            if (i < iuf_lo2 .or. i > iuf_hi2) cycle
          endif
# ifdef MASKING
          if (umask(i,j) <= 0.5) cycle
# endif
          u_act(i,j) = .true.
          do k = 1, N
            kap_f(k) = diff3u(i,j,k)
          enddo
          call nonlocal_face_weights(N,
     &      z_w_c(0,i-1,j), z_w_c(0,i,j),
     &      z_r_c(1,i-1,j), z_r_c(1,i,j),
     &       Hz_c(1,i-1,j),  Hz_c(1,i,j),
     &       hq_c(1,i-1,j),  hq_c(1,i,j),
     &      gam_c(1,i-1,j), gam_c(1,i,j),
     &       r1_c(1,i-1,j),  q1_c(1,i-1,j),
     &       r1_c(1,i  ,j),  q1_c(1,i  ,j),
     &       th_c(1,i-1,j),  th_c(1,i,j),
     &      kap_f, dm_u(i,j), dn_u(i,j),
     &      qp2_use, gstar, sigma_rule, use_sfb,
     &      ub1L(1,i,j), uc1L(1,i,j), uwL(1,i,j),
     &      ub1R(1,i,j), uc1R(1,i,j), uwR(1,i,j), uwS(1,i,j))
        enddo
      enddo

      v_act = .false.
      do j = jvf_lo1, jvf_hi1
        do i = imin, imax
          if (i < istr .or. i > iend) then
            if (j < jvf_lo2 .or. j > jvf_hi2) cycle
          endif
# ifdef MASKING
          if (vmask(i,j) <= 0.5) cycle
# endif
          v_act(i,j) = .true.
          do k = 1, N
            kap_f(k) = diff3v(i,j,k)
          enddo
          call nonlocal_face_weights(N,
     &      z_w_c(0,i,j-1), z_w_c(0,i,j),
     &      z_r_c(1,i,j-1), z_r_c(1,i,j),
     &       Hz_c(1,i,j-1),  Hz_c(1,i,j),
     &       hq_c(1,i,j-1),  hq_c(1,i,j),
     &      gam_c(1,i,j-1), gam_c(1,i,j),
     &       r1_c(1,i,j-1),  q1_c(1,i,j-1),
     &       r1_c(1,i,j  ),  q1_c(1,i,j  ),
     &       th_c(1,i,j-1),  th_c(1,i,j),
     &      kap_f, dn_v(i,j), dm_v(i,j),
     &      qp2_use, gstar, sigma_rule, use_sfb,
     &      vb1L(1,i,j), vc1L(1,i,j), vwL(1,i,j),
     &      vb1R(1,i,j), vc1R(1,i,j), vwR(1,i,j), vwS(1,i,j))
        enddo
      enddo

!-----------------------------------------------------------------------
! Step 3: Loop over tracers: centred 4th-order advection + nonlocal
!         biharmonic (-L^2 at nstp) + vertical advection + vertical mix.
!-----------------------------------------------------------------------
      do itrc = 1, nt

! 3a. Horizontal advection (centred 4th-order via compute_horiz_tracer_fluxes.h)
        do k = 1, N
# include "compute_horiz_tracer_fluxes.h"
          do j = jstr, jend
            do i = istr, iend
              t(i,j,k,nnew,itrc) = t(i,j,k,nnew,itrc) - dt*pm(i,j)
     &                             *pn(i,j)*( FX(i+1,j)-FX(i,j)
     &                                       +FE(i,j+1)-FE(i,j) )
            enddo
          enddo
        enddo

! 3b. Nonlocal neutral biharmonic: Pass 1 (LapT = V^{-1} Q T_nstp)
        do j = jclo, jchi
          dj = max(jstr - j, 0, j - jend)
          do i = iclo, ichi
            di = max(istr - i, 0, i - iend)
            if (di + dj <= 2) then
              do k = 1, N
                T_c(k,i,j)   = t(i,j,k,nstp,itrc)
                tend1(k,i,j) = 0.
              enddo
            endif
          enddo
        enddo

        do j = jmin, jmax
          do i = iuf_lo1, iuf_hi1
            if (.not. u_act(i,j)) cycle
            call nonlocal_face_apply(N,
     &        ub1L(1,i,j), uc1L(1,i,j), uwL(1,i,j),
     &        ub1R(1,i,j), uc1R(1,i,j), uwR(1,i,j), uwS(1,i,j),
     &        T_c(1,i-1,j), T_c(1,i,j),
     &        tend1(1,i-1,j), tend1(1,i,j))
          enddo
        enddo

        do j = jvf_lo1, jvf_hi1
          do i = imin, imax
            if (.not. v_act(i,j)) cycle
            call nonlocal_face_apply(N,
     &        vb1L(1,i,j), vc1L(1,i,j), vwL(1,i,j),
     &        vb1R(1,i,j), vc1R(1,i,j), vwR(1,i,j), vwS(1,i,j),
     &        T_c(1,i,j-1), T_c(1,i,j),
     &        tend1(1,i,j-1), tend1(1,i,j))
          enddo
        enddo

        do j = jmin, jmax
          dj = max(jstr - j, 0, j - jend)
          do i = imin, imax
            di = max(istr - i, 0, i - iend)
            if (di + dj <= 1) then
# ifdef MASKING
              if (rmask(i,j) > 0.5) then
# endif
                cff = pm(i,j)*pn(i,j)
                do k = 1, N
                  LapT(k,i,j) = tend1(k,i,j)*cff / Hz_c(k,i,j)
                enddo
# ifdef MASKING
              else
                do k = 1, N
                  LapT(k,i,j) = 0.
                enddo
              endif
# endif
            endif
          enddo
        enddo

! 3c. Nonlocal neutral biharmonic: Pass 2 (dT = -V^{-1} Q LapT)
        do j = jmin, jmax
          do i = imin, imax
            do k = 1, N
              tend1(k,i,j) = 0.
            enddo
          enddo
        enddo

        do j = jstr, jend
          do i = iuf_lo2, iuf_hi2
            if (.not. u_act(i,j)) cycle
            call nonlocal_face_apply(N,
     &        ub1L(1,i,j), uc1L(1,i,j), uwL(1,i,j),
     &        ub1R(1,i,j), uc1R(1,i,j), uwR(1,i,j), uwS(1,i,j),
     &        LapT(1,i-1,j), LapT(1,i,j),
     &        tend1(1,i-1,j), tend1(1,i,j))
          enddo
        enddo

        do j = jvf_lo2, jvf_hi2
          do i = istr, iend
            if (.not. v_act(i,j)) cycle
            call nonlocal_face_apply(N,
     &        vb1L(1,i,j), vc1L(1,i,j), vwL(1,i,j),
     &        vb1R(1,i,j), vc1R(1,i,j), vwR(1,i,j), vwS(1,i,j),
     &        LapT(1,i,j-1), LapT(1,i,j),
     &        tend1(1,i,j-1), tend1(1,i,j))
          enddo
        enddo

        do j = jstr, jend
          do i = istr, iend
# ifdef MASKING
            if (rmask(i,j) > 0.5) then
# endif
              cff = dt*pm(i,j)*pn(i,j)
              do k = 1, N
                t(i,j,k,nnew,itrc) = t(i,j,k,nnew,itrc)
     &                             - cff*tend1(k,i,j)
              enddo
# ifdef MASKING
            endif
# endif
          enddo
        enddo

! 3d. Vertical advection, surface/solar forcing, and implicit vertical mix
        do j = jstr, jend

# include "compute_vert_tracer_fluxes.h"

          do k = 1, nz
            do i = istr, iend
              t(i,j,k,nnew,itrc) = t(i,j,k,nnew,itrc)
     &           - dt*pm(i,j)*pn(i,j)*(FC(i,k)-FC(i,k-1))
              if (pipe_source) then
                if (pipe_idx(i,j) > 0.) then
                  pidx = pipe_idx(i,j)
                  t(i,j,k,nnew,itrc) = t(i,j,k,nnew,itrc)
     &              + dt*pm(i,j)*pn(i,j)*
     &                pipe_flx(i,j)*pipe_prf(pidx,k)*pipe_trc(pidx,itrc)
                endif
              endif
            enddo
          enddo

          do i = istr, iend
            t(i,j,N,nnew,itrc) = t(i,j,N,nnew,itrc) + dt*stflx(i,j,itrc)
          enddo

# if defined LMD_KPP || defined LMD_BKPP || defined GLS_MIXING
          if (itrc == itemp) then
            do k = N-1, 1, -1
              do i = istr, iend
                cff = srflx(i,j)*swr_frac(i,j,k)
#  if defined LMD_KPP && defined LMD_NONLOCAL
     &              - ghat(i,j,k)*(stflx(i,j,itemp)-srflx(i,j))
#  endif
                t(i,j,k+1,nnew,itemp) = t(i,j,k+1,nnew,itemp) - dt*cff
                t(i,j,k  ,nnew,itemp) = t(i,j,k  ,nnew,itemp) + dt*cff
              enddo
            enddo
#  if defined LMD_KPP && defined LMD_NONLOCAL && defined SALINITY
          elseif (itrc == isalt) then
            do k = N-1, 1, -1
              do i = istr, iend
                cff = -dt*ghat(i,j,k)*stflx(i,j,isalt)
                t(i,j,k+1,nnew,isalt) = t(i,j,k+1,nnew,isalt) - cff
                t(i,j,k  ,nnew,isalt) = t(i,j,k  ,nnew,isalt) + cff
              enddo
            enddo
#  endif
          endif
# endif

! Implicit vertical diffusion (no STABILIZE Akz needed!)
          iAkt = min(itrc, iTandS)
          do i = istr, iend
            DC(i,0) = dt*pm(i,j)*pn(i,j)
            FC(i,1) = 2.*dt*Akt(i,j,1,iAkt)/(Hz(i,j,1)+Hz(i,j,2))
            WC(i,1) = DC(i,0)*Wi(i,j,1)
            cff     = 1./(Hz(i,j,1) + FC(i,1) + max(WC(i,1),0.))
            CF(i,1) = cff*(FC(i,1) - min(WC(i,1),0.))
            DC(i,1) = cff*t(i,j,1,nnew,itrc)
          enddo
          do k = 2, N-1, +1
            do i = istr, iend
              FC(i,k) = 2.*dt*Akt(i,j,k,iAkt)/(Hz(i,j,k)+Hz(i,j,k+1))
              WC(i,k) = Wi(i,j,k)*DC(i,0)
              cff     = 1./( Hz(i,j,k) + FC(i,k) + max(WC(i,k),0.)
     &                     + FC(i,k-1) - min(WC(i,k-1),0.)
     &                     - CF(i,k-1)*(FC(i,k-1) + max(WC(i,k-1),0.)) )
              CF(i,k) = cff*(FC(i,k) - min(WC(i,k),0.))
              DC(i,k) = cff*( t(i,j,k,nnew,itrc) + DC(i,k-1)*(
     &                        FC(i,k-1) + max(WC(i,k-1),0.) ) )
            enddo
          enddo
          do i = istr, iend
            t(i,j,N,nnew,itrc) = ( t(i,j,N,nnew,itrc) + DC(i,N-1)*(
     &                             FC(i,N-1) + max(WC(i,N-1),0.) )
     &                 )/( Hz(i,j,N) + FC(i,N-1) - min(WC(i,N-1),0.)
     &                    - CF(i,N-1)*(FC(i,N-1) + max(WC(i,N-1),0.)) )
# ifdef MASKING
     &                                                      *rmask(i,j)
# endif
          enddo
          do k = N-1, 1, -1
            do i = istr, iend
              t(i,j,k,nnew,itrc) = (DC(i,k)
     &                            + CF(i,k)*t(i,j,k+1,nnew,itrc))
# ifdef MASKING
     &                                                      *rmask(i,j)
# endif
            enddo
          enddo

#ifdef CONST_TRACERS
          do k = 1, N
            do i = istr, iend
              t(i,j,k,nnew,itrc) = t(i,j,k,nstp,itrc)
            enddo
          enddo
#endif
        enddo !<-- j

        call t3dbc_tile (istr,iend,jstr,jend, itrc, wrk1)
      enddo !<-- itrc

# if defined(MARBL)
      call marbldrv_column_physics(istr,iend,jstr,jend,t)
# elif defined(BIOLOGY_BEC2)
      call ecosys_bec2_tile(istr,iend,jstr,jend)
# endif

# if defined EW_PERIODIC || defined NS_PERIODIC || defined MPI
      do itrc = 1, nt-1, 2
        call exchange_xxx( t(:,:,:,nnew,itrc),
     &                     t(:,:,:,nnew,itrc+1) )
      enddo
      if (mod(nt,2) == 1) then
        call exchange_xxx( t(:,:,:,nnew,nt) )
      endif
# endif

      deallocate( z_w_c, z_r_c, Hz_c, r1_c, q1_c, hq_c, gam_c, th_c )
      deallocate( T_c, tend1, LapT )
      deallocate( ub1L, ub1R, uc1L, uwL, uc1R, uwR, uwS, u_act )
      deallocate( vb1L, vb1R, vc1L, vwL, vc1R, vwR, vwS, v_act )
      end

!=======================================================================
      subroutine check_step_t_switches(ierr)
      use param
      use strings
      implicit none
      integer ierr, is, ie, lenstr

      ie = lenstr(cpps)
      is = ie + 2 ; ie = is + 20
      if (ie > max_opt_size) goto 99
      cpps(is:ie) = '<step3d_t_NONLOCAL.F>'
# include "track_advec_switches.h"
      return
  99  mpi_master_only write(*,'(/1x,2A/12x,A/)') '### ERROR: ',
     &  'Insufficient length of string "cpps" in file "strings".',
     &  'Increase parameter "max_opt_size" and recompile.'
      ierr = ierr + 1
      end
#else
      subroutine step3d_t_nonlocal_empty
      end
#endif /* SOLVE3D */
#endif /* REDI_NONLOCAL */
