      integer :: i, j, k
      do k = 0, nz
        do j = 0, ny+1
          do i = 0, nx+1
            Akv(i,j,k) = 1.0e-4
            Akt(i,j,k,itemp) = 1.0e-5
#ifdef SALINITY
            Akt(i,j,k,isalt) = 1.0e-5
#endif
          enddo
        enddo
      enddo
