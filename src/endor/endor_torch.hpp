#pragma once
// What the libtorch trainers that replaced Python scripts (PCE-Net's, LIRA's probing model) need
// beyond libtorch's C++ API: torch.optim.Adam's step exactly as PyTorch takes it on CPU, and
// PyTorch's thread setting for the length of a training.
#include "endor_runner.hpp"
#include <torch/torch.h>

namespace endor
{
    // torch.optim.Adam on CPU tensors (no AMSGrad), as PyTorch steps it there: its single-tensor
    // implementation, with weight decay added to the gradient. libtorch's own torch::optim::Adam
    // updates the first moment with mul_ and add_ instead of lerp_, which rounds differently.
    class ENDORAdam
    {
    public:
        double learning_rate; // a scheduler may change it between steps, as param_groups' lr

        ENDORAdam(const std::vector<torch::Tensor> &parameters, double learning_rate, double weight_decay = 0, double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8) : learning_rate(learning_rate), parameters_(parameters), weight_decay_(weight_decay), beta1_(beta1), beta2_(beta2), epsilon_(epsilon), steps_(parameters.size(), 0)
        {
            for (const auto &parameter : parameters_)
            {
                averages_.push_back(torch::zeros_like(parameter, torch::MemoryFormat::Preserve));
                square_averages_.push_back(torch::zeros_like(parameter, torch::MemoryFormat::Preserve));
            }
        }

        // One step of every parameter that has a gradient; each counts its own steps.
        void step()
        {
            torch::NoGradGuard no_grad;
            for (size_t p = 0; p < parameters_.size(); ++p)
            {
                auto parameter = parameters_[p];
                if (!parameter.grad().defined())
                    continue;
                steps_[p] += 1;
                auto gradient = parameter.grad();
                if (weight_decay_ != 0)
                    gradient = gradient.add(parameter, weight_decay_);
                averages_[p].lerp_(gradient, 1 - beta1_);
                square_averages_[p].mul_(beta2_).addcmul_(gradient, gradient, 1 - beta2_);
                const double step_size = learning_rate / (1 - std::pow(beta1_, steps_[p]));
                // PyTorch takes the root as Python's ** 0.5, which is pow, not sqrt.
                const double correction2_root = std::pow(1 - std::pow(beta2_, steps_[p]), 0.5);
                parameter.addcdiv_(averages_[p], (square_averages_[p].sqrt() / correction2_root).add_(epsilon_), -step_size);
            }
        }

    private:
        std::vector<torch::Tensor> parameters_, averages_, square_averages_;
        double weight_decay_, beta1_, beta2_, epsilon_;
        std::vector<double> steps_;
    };

    // PyTorch's threads for one training, back to one when it ends, as the runner keeps OpenMP
    // at one thread outside preparation (PyTorch's threads are OpenMP's).
    struct ENDORTorchThreads
    {
        explicit ENDORTorchThreads(int count) { torch::set_num_threads(count); }
        ~ENDORTorchThreads() { torch::set_num_threads(1); }
    };
} // namespace endor
