#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <cstdint>
#include <stdexcept>

#include "cuda/cuda_backend.hpp"

namespace nb = nanobind;
using namespace rftrace;

namespace {
using ConstFloat2D = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstFloat1D = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstUint2D = nb::ndarray<const uint32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstUint1D = nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using MutFloat1D = nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using MutInt1D = nb::ndarray<int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using MutBool1D = nb::ndarray<bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

RayBatchView make_ray_view(const ConstFloat2D& o, const ConstFloat2D& d, const ConstFloat1D& tmin,
                           const ConstFloat1D& tmax) {
    const std::size_t n = o.shape(0);
    if (o.shape(1) != 3 || d.shape(0) != n || d.shape(1) != 3)
        throw std::invalid_argument("origins and directions must be (R, 3)");
    if (tmin.shape(0) != n || tmax.shape(0) != n) throw std::invalid_argument("tmin/tmax must be (R,)");
    return RayBatchView{o.data(), d.data(), tmin.data(), tmax.data(), n};
}
}  // namespace

NB_MODULE(_cuda, m) {
    m.doc() = "RFTrace native custom CUDA BVH traversal backend (nanobind, zero-copy NumPy)";
    nb::module_::import_("rftrace._core");

    nb::class_<CudaConfig>(m, "CudaConfig")
        .def(nb::init<>())
        .def_rw("bvh_source", &CudaConfig::bvh_source)
        .def_rw("scheduler", &CudaConfig::scheduler)
        .def_rw("leaf_size", &CudaConfig::leaf_size)
        .def_rw("max_rays_per_launch", &CudaConfig::max_rays_per_launch)
        .def_rw("ray_budget_bytes", &CudaConfig::ray_budget_bytes)
        .def_rw("max_vram_bytes", &CudaConfig::max_vram_bytes);

    nb::class_<CudaBackend>(m, "CudaSession")
        .def(nb::init<const CudaConfig&>(), nb::arg("config") = CudaConfig())
        .def(
            "build",
            [](CudaBackend& self, ConstFloat2D vertices, ConstUint2D indices, ConstUint1D geom_ids) {
                if (vertices.shape(1) != 3) throw std::invalid_argument("vertices must be (N,3)");
                if (indices.shape(1) != 3) throw std::invalid_argument("indices must be (M,3)");
                if (geom_ids.shape(0) != indices.shape(0)) throw std::invalid_argument("geom_ids must be (M,)");
                const std::size_t nv = vertices.shape(0), nt = indices.shape(0);
                nb::gil_scoped_release release;
                return self.build(vertices.data(), nv, indices.data(), nt, geom_ids.data());
            },
            nb::arg("vertices"), nb::arg("indices"), nb::arg("geom_ids"))
        .def("clear", &CudaBackend::clear)
        .def("release_ray_buffers", &CudaBackend::release_ray_buffers)
        .def("has_scene", &CudaBackend::has_scene)
        .def("resident_device_bytes", &CudaBackend::resident_device_bytes)
        .def("capabilities", &CudaBackend::capabilities)
        .def("last_build_stats", &CudaBackend::last_build_stats)
        .def(
            "closest_hit_into",
            [](const CudaBackend& self, ConstFloat2D o, ConstFloat2D d, ConstFloat1D tmin,
               ConstFloat1D tmax, MutFloat1D out_t, MutInt1D out_prim, MutInt1D out_geom,
               MutFloat1D out_u, MutFloat1D out_v) {
                const RayBatchView rays = make_ray_view(o, d, tmin, tmax);
                const std::size_t n = rays.count;
                if (out_t.shape(0) != n || out_prim.shape(0) != n || out_geom.shape(0) != n ||
                    out_u.shape(0) != n || out_v.shape(0) != n)
                    throw std::invalid_argument("output arrays must be (R,)");
                ClosestHitView outv{out_t.data(), out_prim.data(), out_geom.data(), out_u.data(),
                                    out_v.data()};
                nb::gil_scoped_release release;
                return self.closest_hit(rays, outv);
            },
            nb::arg("origins"), nb::arg("directions"), nb::arg("tmin"), nb::arg("tmax"),
            nb::arg("out_t"), nb::arg("out_prim"), nb::arg("out_geom"), nb::arg("out_u"), nb::arg("out_v"))
        .def(
            "any_hit_into",
            [](const CudaBackend& self, ConstFloat2D o, ConstFloat2D d, ConstFloat1D tmin,
               ConstFloat1D tmax, MutBool1D out_hit) {
                const RayBatchView rays = make_ray_view(o, d, tmin, tmax);
                if (out_hit.shape(0) != rays.count) throw std::invalid_argument("out_hit must be (R,)");
                static_assert(sizeof(bool) == sizeof(uint8_t));
                AnyHitView outv{reinterpret_cast<uint8_t*>(out_hit.data())};
                nb::gil_scoped_release release;
                return self.any_hit(rays, outv);
            },
            nb::arg("origins"), nb::arg("directions"), nb::arg("tmin"), nb::arg("tmax"),
            nb::arg("out_hit"));
}