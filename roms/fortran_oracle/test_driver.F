      program test_driver
      use redi_nonlocal_mod
      implicit none
      integer :: nx, ny, N, sigma_rule, sfb_int
      logical :: use_sfb
      real    :: dx, dy, qp2, gstar
      integer :: i, j, k
      integer, allocatable :: mask(:,:)
      real, allocatable :: z_w(:,:,:), z_r(:,:,:), Hz(:,:,:)
      real, allocatable :: r1(:,:,:), q1(:,:,:), T(:,:,:)
      real, allocatable :: kx(:,:,:), ky(:,:,:)
      real, allocatable :: hq(:,:,:), gam(:,:,:), th(:,:,:)
      real, allocatable :: tend1(:,:,:), LapT(:,:,:)
      real, allocatable :: tend2(:,:,:), bih(:,:,:)
      integer, allocatable :: b1L(:), b1R(:)
      real, allocatable :: c1L(:), wL(:), c1R(:), wR(:), w_sig(:)

      open(10, file='oracle_in.bin', form='unformatted',
     &     access='stream', status='old')
      read(10) nx, ny, N, sigma_rule, sfb_int
      read(10) dx, dy, qp2, gstar
      use_sfb = (sfb_int /= 0)

      allocate(mask(nx,ny))
      allocate(z_w(0:N,nx,ny), z_r(N,nx,ny), Hz(N,nx,ny))
      allocate(r1(N,nx,ny), q1(N,nx,ny), T(N,nx,ny))
      allocate(kx(N,nx-1,ny), ky(N,nx,ny-1))
      allocate(hq(N,nx,ny), gam(N,nx,ny), th(N,nx,ny))
      allocate(tend1(N,nx,ny), LapT(N,nx,ny))
      allocate(tend2(N,nx,ny), bih(N,nx,ny))
      allocate(b1L(N), b1R(N), c1L(N), wL(N), c1R(N), wR(N), w_sig(N))

      read(10) mask
      read(10) z_w
      read(10) z_r
      read(10) Hz
      read(10) r1
      read(10) q1
      read(10) T
      read(10) kx
      read(10) ky
      close(10)

      do j = 1, ny
        do i = 1, nx
          if (mask(i,j) == 1) then
            call nonlocal_col_geom(N, z_w(:,i,j), z_r(:,i,j),
     &        Hz(:,i,j), r1(:,i,j), q1(:,i,j), qp2, gstar,
     &        hq(:,i,j), gam(:,i,j), th(:,i,j))
          endif
        enddo
      enddo

! Pass 1: LapT = V^{-1} Q T
      tend1 = 0.
      do j = 1, ny
        do i = 1, nx-1
          if (mask(i,j) == 1 .and. mask(i+1,j) == 1) then
            call nonlocal_face_weights(N,
     &        z_w(:,i,j), z_w(:,i+1,j), z_r(:,i,j), z_r(:,i+1,j),
     &        Hz(:,i,j), Hz(:,i+1,j), hq(:,i,j), hq(:,i+1,j),
     &        gam(:,i,j), gam(:,i+1,j),
     &        r1(:,i,j), q1(:,i,j), r1(:,i+1,j), q1(:,i+1,j),
     &        th(:,i,j), th(:,i+1,j), kx(:,i,j), dx, dy,
     &        qp2, gstar, sigma_rule, use_sfb,
     &        b1L, c1L, wL, b1R, c1R, wR, w_sig)
            call nonlocal_face_apply(N, b1L, c1L, wL, b1R, c1R, wR,
     &        w_sig, T(:,i,j), T(:,i+1,j), tend1(:,i,j), tend1(:,i+1,j))
          endif
        enddo
      enddo
      do j = 1, ny-1
        do i = 1, nx
          if (mask(i,j) == 1 .and. mask(i,j+1) == 1) then
            call nonlocal_face_weights(N,
     &        z_w(:,i,j), z_w(:,i,j+1), z_r(:,i,j), z_r(:,i,j+1),
     &        Hz(:,i,j), Hz(:,i,j+1), hq(:,i,j), hq(:,i,j+1),
     &        gam(:,i,j), gam(:,i,j+1),
     &        r1(:,i,j), q1(:,i,j), r1(:,i,j+1), q1(:,i,j+1),
     &        th(:,i,j), th(:,i,j+1), ky(:,i,j), dy, dx,
     &        qp2, gstar, sigma_rule, use_sfb,
     &        b1L, c1L, wL, b1R, c1R, wR, w_sig)
            call nonlocal_face_apply(N, b1L, c1L, wL, b1R, c1R, wR,
     &        w_sig, T(:,i,j), T(:,i,j+1), tend1(:,i,j), tend1(:,i,j+1))
          endif
        enddo
      enddo

      LapT = 0.
      do j = 1, ny
        do i = 1, nx
          if (mask(i,j) == 1) then
            do k = 1, N
              LapT(k,i,j) = tend1(k,i,j) / (dx*dy*Hz(k,i,j))
            enddo
          endif
        enddo
      enddo

! Pass 2: bih = -V^{-1} Q LapT
      tend2 = 0.
      do j = 1, ny
        do i = 1, nx-1
          if (mask(i,j) == 1 .and. mask(i+1,j) == 1) then
            call nonlocal_face_weights(N,
     &        z_w(:,i,j), z_w(:,i+1,j), z_r(:,i,j), z_r(:,i+1,j),
     &        Hz(:,i,j), Hz(:,i+1,j), hq(:,i,j), hq(:,i+1,j),
     &        gam(:,i,j), gam(:,i+1,j),
     &        r1(:,i,j), q1(:,i,j), r1(:,i+1,j), q1(:,i+1,j),
     &        th(:,i,j), th(:,i+1,j), kx(:,i,j), dx, dy,
     &        qp2, gstar, sigma_rule, use_sfb,
     &        b1L, c1L, wL, b1R, c1R, wR, w_sig)
            call nonlocal_face_apply(N, b1L, c1L, wL, b1R, c1R, wR,
     &        w_sig, LapT(:,i,j), LapT(:,i+1,j),
     &        tend2(:,i,j), tend2(:,i+1,j))
          endif
        enddo
      enddo
      do j = 1, ny-1
        do i = 1, nx
          if (mask(i,j) == 1 .and. mask(i,j+1) == 1) then
            call nonlocal_face_weights(N,
     &        z_w(:,i,j), z_w(:,i,j+1), z_r(:,i,j), z_r(:,i,j+1),
     &        Hz(:,i,j), Hz(:,i,j+1), hq(:,i,j), hq(:,i,j+1),
     &        gam(:,i,j), gam(:,i,j+1),
     &        r1(:,i,j), q1(:,i,j), r1(:,i,j+1), q1(:,i,j+1),
     &        th(:,i,j), th(:,i,j+1), ky(:,i,j), dy, dx,
     &        qp2, gstar, sigma_rule, use_sfb,
     &        b1L, c1L, wL, b1R, c1R, wR, w_sig)
            call nonlocal_face_apply(N, b1L, c1L, wL, b1R, c1R, wR,
     &        w_sig, LapT(:,i,j), LapT(:,i,j+1),
     &        tend2(:,i,j), tend2(:,i,j+1))
          endif
        enddo
      enddo

      bih = 0.
      do j = 1, ny
        do i = 1, nx
          if (mask(i,j) == 1) then
            do k = 1, N
              bih(k,i,j) = -tend2(k,i,j) / (dx*dy*Hz(k,i,j))
            enddo
          endif
        enddo
      enddo

      open(11, file='oracle_out.bin', form='unformatted',
     &     access='stream', status='replace')
      write(11) LapT
      write(11) bih
      close(11)
      end program test_driver
