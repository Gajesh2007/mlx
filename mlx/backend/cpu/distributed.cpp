// Copyright © 2024 Apple Inc.

#include <cassert>

#include "mlx/allocator.h"
#include "mlx/backend/cpu/copy.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/distributed/primitives.h"

namespace mlx::core::distributed {

std::pair<array, bool> ensure_row_contiguous(const array& arr, Stream stream) {
  if (arr.flags().row_contiguous) {
    return {arr, false};
  } else {
    return {contiguous_copy_cpu(arr, stream), true};
  }
};

void AllReduce::eval_cpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  assert(inputs.size() == 1);
  assert(outputs.size() == 1);

  auto donate_or_copy = [s = stream()](const array& in, array& out) {
    if (in.flags().row_contiguous) {
      if (in.is_donatable()) {
        out.copy_shared_buffer(in);
      } else {
        out.set_data(allocator::malloc(out.nbytes()));
      }
      return in;
    } else {
      array arr_copy = contiguous_copy_cpu(in, s);
      out.copy_shared_buffer(arr_copy);
      return arr_copy;
    }
  };

  auto in = donate_or_copy(inputs[0], outputs[0]);
  switch (reduce_type_) {
    case Sum:
      distributed::detail::all_sum(group(), in, outputs[0], stream());
      break;
    case Max:
      distributed::detail::all_max(group(), in, outputs[0], stream());
      break;
    case Min:
      distributed::detail::all_min(group(), in, outputs[0], stream());
      break;
    default:
      throw std::runtime_error(
          "Only all reduce sum, min and max are supported for now");
  }
}

void MaskedAllReduce::eval_cpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  assert(inputs.size() == 2);  // x and mask
  assert(outputs.size() == 1);

  auto& x_in = inputs[0];
  auto& mask_in = inputs[1];
  auto ws = group().size();

  // Allocate output buffer
  outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));

  // Ensure x is contiguous — get a working buffer
  auto [x_contig, x_copied] = ensure_row_contiguous(x_in, stream());

  // Add mask to x IN-PLACE in the contiguous buffer (fused, no extra kernel)
  {
    auto* xdata = x_contig.data<float>();
    auto mask_contig = mask_in.flags().row_contiguous
        ? mask_in
        : contiguous_copy_cpu(mask_in, stream());
    auto* mdata = mask_contig.data<float>();
    auto n = x_contig.data_size();
    auto mn = mask_contig.data_size();
    for (size_t i = 0; i < n; i++) {
      xdata[i] += mdata[i % mn];  // broadcast mask
    }
  }

  // All-sum the masked data (RDMA sends masked buffer)
  distributed::detail::all_sum(group(), x_contig, outputs[0], stream());

  // Subtract ws * mask from output (fused, no extra kernel)
  {
    auto* odata = outputs[0].data<float>();
    auto mask_contig = mask_in.flags().row_contiguous
        ? mask_in
        : contiguous_copy_cpu(mask_in, stream());
    auto* mdata = mask_contig.data<float>();
    auto n = outputs[0].data_size();
    auto mn = mask_contig.data_size();
    for (size_t i = 0; i < n; i++) {
      odata[i] -= static_cast<float>(ws) * mdata[i % mn];
    }
  }

  if (x_copied) {
    auto& enc = cpu::get_command_encoder(stream());
    enc.add_temporary(x_contig);
  }
}

void AllGather::eval_cpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  assert(inputs.size() == 1);
  assert(outputs.size() == 1);

  auto [in, copied] = ensure_row_contiguous(inputs[0], stream());
  outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
  distributed::detail::all_gather(group(), in, outputs[0], stream());
  if (copied) {
    auto& enc = cpu::get_command_encoder(stream());
    enc.add_temporary(in);
  }
}

void Send::eval_cpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  assert(inputs.size() == 1);
  assert(outputs.size() == 1);

  auto [in, copied] = ensure_row_contiguous(inputs[0], stream());
  distributed::detail::send(group(), in, dst_, stream());
  outputs[0].copy_shared_buffer(inputs[0]);
  if (copied) {
    auto& enc = cpu::get_command_encoder(stream());
    enc.add_temporary(in);
  }
}

void Recv::eval_cpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  assert(inputs.size() == 0);
  assert(outputs.size() == 1);

  outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
  distributed::detail::recv(group(), outputs[0], src_, stream());
}

void ReduceScatter::eval_cpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  throw std::runtime_error("[ReduceScatter] Not implemented yet.");
}
} // namespace mlx::core::distributed
