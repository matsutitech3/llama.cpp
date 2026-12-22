// MPI ping-pong between rank 0 and 1 (pipeline P0): one-way latency and bandwidth for 8 B .. 64 MiB messages.
//   mpicc -O2 -o mpi-pingpong mpi-pingpong.c ; srun --mpi=pmix -N 2 --ntasks-per-node=1 ./mpi-pingpong
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char ** argv) {
    MPI_Init(&argc, &argv);
    int rank, n; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &n);
    if (n < 2) { if (!rank) printf("need 2 ranks\n"); MPI_Finalize(); return 1; }
    char name[MPI_MAX_PROCESSOR_NAME]; int nl; MPI_Get_processor_name(name, &nl);
    char other[MPI_MAX_PROCESSOR_NAME] = {0};
    if (rank == 0) MPI_Recv(other, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 1, 9, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    else if (rank == 1) MPI_Send(name, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, 9, MPI_COMM_WORLD);
    if (!rank) printf("   ranks on %s and %s\n   %12s %12s %12s\n", name, other, "bytes", "one-way us", "GB/s");
    const size_t maxb = (size_t) 64 << 20;
    char * buf = (char *) malloc(maxb); memset(buf, 1, maxb);
    for (size_t b = 8; b <= maxb; b *= 4) {
        int reps = b < 65536 ? 2000 : (b < (4 << 20) ? 200 : 20);
        if (rank < 2) {
            for (int w = 0; w < 10; w++) {
                if (rank == 0) { MPI_Send(buf, (int) b, MPI_CHAR, 1, 0, MPI_COMM_WORLD); MPI_Recv(buf, (int) b, MPI_CHAR, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE); }
                else { MPI_Recv(buf, (int) b, MPI_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE); MPI_Send(buf, (int) b, MPI_CHAR, 0, 0, MPI_COMM_WORLD); }
            }
            double t0 = MPI_Wtime();
            for (int r = 0; r < reps; r++) {
                if (rank == 0) { MPI_Send(buf, (int) b, MPI_CHAR, 1, 0, MPI_COMM_WORLD); MPI_Recv(buf, (int) b, MPI_CHAR, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE); }
                else { MPI_Recv(buf, (int) b, MPI_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE); MPI_Send(buf, (int) b, MPI_CHAR, 0, 0, MPI_COMM_WORLD); }
            }
            double dt = (MPI_Wtime() - t0) / reps / 2;
            if (!rank) printf("   %12zu %12.2f %12.3f\n", b, dt * 1e6, b / dt / 1e9);
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
    free(buf); MPI_Finalize(); return 0;
}
