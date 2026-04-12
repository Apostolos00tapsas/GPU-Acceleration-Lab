#include "dli.h"
#include <thrust/device_vector.h>
#include <thrust/transform.h>
#include <thrust/for_each.h>
#include <thrust/sequence.h>
#include <thrust/execution_policy.h>

// FIXME(Step 1): accept device containers instead of `std::vector<float>`
void update_hx(int n, float dx, float dy, float dt, thrust::device_vector<float> &hx,
               thrust::device_vector<float> &ez, thrust::device_vector<float> &buffer) {
    
    // Προσθήκη __device__ στη lambda
    thrust::transform(thrust::device, ez.begin() + n, ez.end(), ez.begin(), buffer.begin(),
                      [] __device__ (float x, float y) { return x - y; });

    thrust::transform(thrust::device, hx.begin(), hx.end() - n, buffer.begin(), hx.begin(),
                      [dt, dy] __device__ (float h, float cex) {
                          return h - dli::C0 * dt / 1.3f * cex / dy;
                      });
}

// FIXME(Step 1): accept device containers instead of `std::vector<float>`
void update_hy(int n, float dx, float dy, float dt, thrust::device_vector<float> &hy,
               thrust::device_vector<float> &ez, thrust::device_vector<float> &buffer) {
    
    thrust::transform(thrust::device, ez.begin() + 1, ez.end(), ez.begin(), buffer.begin(),
                      [] __device__ (float x, float y) { return x - y; });

    thrust::transform(thrust::device, hy.begin(), hy.end() - 1, buffer.begin(), hy.begin(),
                      [dt, dx] __device__ (float h, float cey) {
                          return h - dli::C0 * dt / 1.3f * cey / dx;
                      });
}

// FIXME(Step 1): accept device containers instead of `std::vector<float>`
void update_dz(int n, float dx, float dy, float dt, thrust::device_vector<float> &hx_vec,
               thrust::device_vector<float> &hy_vec, thrust::device_vector<float> &dz_vec,
               thrust::device_vector<int> &cell_ids) {
    
    // Εξάγουμε "raw pointers" για να διαβαστούν σωστά μέσα από τη Device Lambda
    float* hx = thrust::raw_pointer_cast(hx_vec.data());
    float* hy = thrust::raw_pointer_cast(hy_vec.data());
    float* dz = thrust::raw_pointer_cast(dz_vec.data());

    thrust::for_each(thrust::device, cell_ids.begin(), cell_ids.end(),
                     [n, dx, dy, dt, hx, hy, dz] __device__ (int cell_id) {
                         if (cell_id > n) {
                             float hx_diff = hx[cell_id] - hx[cell_id - n];
                             float hy_diff = hy[cell_id] - hy[cell_id - 1];
                             dz[cell_id] += dli::C0 * dt * (hx_diff / dx + hy_diff / dy);
                         }
                     });
}

// FIXME(Step 1): accept device containers instead of `std::vector<float>`
void update_ez(thrust::device_vector<float> &ez, thrust::device_vector<float> &dz) {
    thrust::transform(thrust::device, dz.begin(), dz.end(), ez.begin(),
                      [] __device__ (float d) { return d / 1.3f; });
}

// Αφαιρέθηκε η συνάρτηση copy_to_host σύμφωνα με το "FIXME(Step 1): Remove this function"

// Do not change the signature of this function
void simulate(int cells_along_dimension, float dx, float dy, float dt,
              thrust::device_vector<float> &d_hx,
              thrust::device_vector<float> &d_hy,
              thrust::device_vector<float> &d_dz,
              thrust::device_vector<float> &d_ez) {
    
    int cells = cells_along_dimension * cells_along_dimension;
    
    // Αφαιρέθηκαν τα copy_to_host και τα std::vector. Όλα γίνονται απευθείας στην GPU.
    thrust::device_vector<int> cell_ids(cells);
    thrust::sequence(thrust::device, cell_ids.begin(), cell_ids.end()); // Αντί για for loop γεμίζει το vector με 0, 1, 2...
    
    thrust::device_vector<float> buffer(cells);

    for (int step = 0; step < dli::steps; step++) {
        update_hx(cells_along_dimension, dx, dy, dt, d_hx, d_ez, buffer);
        update_hy(cells_along_dimension, dx, dy, dt, d_hy, d_ez, buffer);
        update_dz(cells_along_dimension, dx, dy, dt, d_hx, d_hy, d_dz, cell_ids);
        update_ez(d_ez, d_dz);
    }
}