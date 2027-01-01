#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct ggml_tensor;

class llama_io_write_i {
public:
    llama_io_write_i() = default;
    virtual ~llama_io_write_i() = default;

    virtual void write(const void * src, size_t size) = 0;
    virtual void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    virtual bool layout_only() const { return false; }

    // a file for one stage of a pipeline takes the layers of that stage only (LLAMA_STATE_CUTS)
    virtual bool want(int /*il*/) const { return true; }

    // a file for one node of a tensor-parallel group takes that node's key / value heads only (LLAMA_STATE_TP): the bytes [from, from + n) of a row of row_size bytes with n_head heads
    virtual void share(uint64_t row_size, uint32_t /*n_head*/, uint64_t & from, uint64_t & n) const { from = 0; n = row_size; }
    // is this such a file
    virtual bool shared() const { return false; }
    // rows of row_size bytes from offset on, of each the given parts { from, bytes } one after another, then zeros up to out_size bytes
    virtual void write_parts(ggml_tensor * tensor, size_t offset, size_t n_rows, size_t row_size, const std::vector<std::pair<uint64_t, uint64_t>> & /*parts*/, size_t /*out_size*/) { write_tensor(tensor, offset, n_rows * row_size); }
    // rows of row_size bytes from offset on, of each the bytes [from, from + n)
    virtual void write_rows(ggml_tensor * tensor, size_t offset, size_t n_rows, size_t row_size, size_t /*from*/, size_t /*n*/) { write_tensor(tensor, offset, n_rows * row_size); }

    // bytes written so far
    virtual size_t n_bytes() = 0;

    void write_string(const std::string & str);
};

class llama_io_read_i {
public:
    llama_io_read_i() = default;
    virtual ~llama_io_read_i() = default;

    virtual void read(void * dst, size_t size) = 0;
    virtual void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // a state that comes in parts, each with some of the layers (the stages of a pipeline): the reads that follow belong to layer il, -1: to every part
    virtual void select(int /*il*/) {}
    // a layer count that is the sum over the parts
    virtual uint32_t read_layer_count() { uint32_t n; read(&n, sizeof(n)); return n; }

    // rows of row_size bytes of which the tensor takes the given parts { from, bytes }, one after another (a node of a tensor-parallel group loads a state with all heads)
    virtual void read_rows(ggml_tensor * tensor, size_t offset, size_t n_rows, size_t row_size, const std::vector<std::pair<uint64_t, uint64_t>> & parts);

    // drop tensor data that has been read but not yet applied (e.g. when a restore fails)
    virtual void discard() {}

    // bytes read so far
    virtual size_t n_bytes() = 0;

    void read_string(std::string & str);
};
