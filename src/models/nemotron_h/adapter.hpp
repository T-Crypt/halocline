// src/models/nemotron_h/adapter.hpp - the NemotronH-MoE adapter registration.
#pragma once

#include "halo/model/adapter.hpp"

#include <memory>

namespace halo::models::nemotron_h {
std::unique_ptr<model::ModelAdapter> make_adapter();
}
