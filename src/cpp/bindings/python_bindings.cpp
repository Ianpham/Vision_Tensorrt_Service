// src/cpp/bindings/python_bindings.cpp
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/chrono.h>
#include "../core/tensorrt_engine.h"
#include "../core/context_pool.h"
#include "../inference/batch_processor.h"

namespace py = pybind11;
using namespace vision_tensorrt;

// src/cpp/bindings/python_bindings.cpp (continued)
PYBIND11_MODULE(vision_tensorrt_cpp, m) {
   m.doc() = "High-performance TensorRT inference engine";

   // InferenceMetrics struct
   py::class_<InferenceMetrics>(m, "InferenceMetrics")
       .def_readwrite("preprocessing_time_ms", &InferenceMetrics::preprocessing_time_ms)
       .def_readwrite("inference_time_ms", &InferenceMetrics::inference_time_ms)
       .def_readwrite("postprocessing_time_ms", &InferenceMetrics::postprocessing_time_ms)
       .def_readwrite("total_time_ms", &InferenceMetrics::total_time_ms)
       .def_readwrite("batch_size", &InferenceMetrics::batch_size);

   // TensorRTEngine class
   py::class_<TensorRTEngine>(m, "TensorRTEngine")
       .def(py::init<const std::string&, int>(), 
            py::arg("engine_path"), py::arg("num_contexts") = 4)
       .def("infer", [](TensorRTEngine& self, py::array_t<float> input) {
           py::buffer_info buf = input.request();
           if (buf.ndim != 1) {
               throw std::runtime_error("Input array must be 1-dimensional");
           }
           
           size_t output_elements = self.get_output_size() / sizeof(float);
           auto output = py::array_t<float>(output_elements);
           py::buffer_info output_buf = output.request();
           
           bool success = self.infer(
               static_cast<float*>(buf.ptr),
               static_cast<float*>(output_buf.ptr)
           );
           
           if (!success) {
               throw std::runtime_error("Inference failed");
           }
           
           return output;
       })
       .def("batch_infer", [](TensorRTEngine& self, py::array_t<float> input_batch) {
           py::buffer_info buf = input_batch.request();
           if (buf.ndim != 2) {
               throw std::runtime_error("Input batch must be 2-dimensional");
           }
           
           int batch_size = static_cast<int>(buf.shape[0]);
           size_t output_elements = (self.get_output_size() / sizeof(float)) * batch_size;
           
           auto output = py::array_t<float>({batch_size, static_cast<int>(self.get_output_size() / sizeof(float))});
           py::buffer_info output_buf = output.request();
           
           bool success = self.batch_infer(
               static_cast<float*>(buf.ptr),
               static_cast<float*>(output_buf.ptr),
               batch_size
           );
           
           if (!success) {
               throw std::runtime_error("Batch inference failed");
           }
           
           return output;
       })
       .def("get_input_size", &TensorRTEngine::get_input_size)
       .def("get_output_size", &TensorRTEngine::get_output_size)
       .def("get_num_contexts", &TensorRTEngine::get_num_contexts)
       .def("get_performance_metrics", &TensorRTEngine::get_performance_metrics)
       .def("reset_metrics", &TensorRTEngine::reset_metrics);

   // ContextPool class
   py::class_<ContextPool>(m, "ContextPool")
       .def(py::init<int>())
       .def("acquire_context", &ContextPool::acquire_context)
       .def("try_acquire_context", &ContextPool::try_acquire_context)
       .def("release_context", &ContextPool::release_context)
       .def("get_available_contexts", &ContextPool::get_available_contexts)
       .def("get_active_contexts", &ContextPool::get_active_contexts)
       .def("get_avg_wait_time", &ContextPool::get_avg_wait_time)
       .def("is_healthy", &ContextPool::is_healthy)
       .def("reset_statistics", &ContextPool::reset_statistics);

   // BatchProcessor class
   py::class_<BatchProcessor>(m, "BatchProcessor")
       .def(py::init<const std::string&, size_t, std::chrono::milliseconds, int>(),
            py::arg("engine_path"), py::arg("max_batch_size") = 16,
            py::arg("batch_timeout") = std::chrono::milliseconds(10),
            py::arg("num_workers") = 2)
       .def("submit_inference", [](BatchProcessor& self, py::array_t<float> input) {
           py::buffer_info buf = input.request();
           std::vector<float> input_vec(static_cast<float*>(buf.ptr), 
                                      static_cast<float*>(buf.ptr) + buf.size);
           
           auto future = self.submit_inference(input_vec);
           
           // Convert future to Python-compatible format
           return py::cast(future.get());
       })
       .def("get_metrics", &BatchProcessor::get_metrics)
       .def("reset_metrics", &BatchProcessor::reset_metrics)
       .def("start", &BatchProcessor::start)
       .def("stop", &BatchProcessor::stop);

   // BatchMetrics struct
   py::class_<BatchProcessor::BatchMetrics>(m, "BatchMetrics")
       .def_readwrite("avg_batch_size", &BatchProcessor::BatchMetrics::avg_batch_size)
       .def_readwrite("avg_processing_time_ms", &BatchProcessor::BatchMetrics::avg_processing_time_ms)
       .def_readwrite("requests_per_second", &BatchProcessor::BatchMetrics::requests_per_second)
       .def_readwrite("batches_per_second", &BatchProcessor::BatchMetrics::batches_per_second)
       .def_readwrite("total_requests", &BatchProcessor::BatchMetrics::total_requests)
       .def_readwrite("total_batches", &BatchProcessor::BatchMetrics::total_batches);
}