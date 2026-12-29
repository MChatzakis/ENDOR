#pragma once
// PCE-Net's training, in this process: Endor's port of endor_train.py, which trained it with the
// authors' trainer (nprobe_estimator/trainer.py) in PyTorch until 2026-11-16. It runs on
// libtorch, PyTorch's own C++ library, and repeats the script's operations in the same order, so
// it trains the same model:
//   1. The held-out rows, the trainer's validation set: the first round(holdout x rows) (at least
//      one) of np.random.default_rng(seed).permutation(rows).
//   2. Each input's mean and standard deviation over the training rows, in float32 as numpy
//      computes them, which normalize every input.
//   3. ProbeEstimator (nprobe_estimator/model/Nprobe_Estimator.py), its layers created in
//      the same order after torch.manual_seed(seed), so that they draw the same initial weights.
//   4. The Trainer's epochs, with run.py's settings: the training rows in shuffled batches, as a
//      DataLoader with shuffle=True draws them; utils.our_loss; torch.optim.Adam's step on CPU;
//      the learning rate halved every 20 epochs (StepLR); then the loss on the held-out rows, also
//      in shuffled batches. Training stops 30 epochs after the lowest held-out loss, or at an
//      average training loss above 1e6 or below 1e-6, and keeps the weights of that epoch.
// The files it writes are described in endor_pce.hpp. The numpy ports are in
// src/endor/endor_numpy.hpp, the Adam step in src/endor/endor_torch.hpp.
#include "../../endor/endor_numpy.hpp"
#include "../../endor/endor_torch.hpp"
#include <ATen/CPUGeneratorImpl.h>

namespace pce
{
    // ProbeEstimator with the sizes run.py uses (its defaults): a query encoder, whose convolution
    // and average pooling of each sub-vector feed two layers to 32 outputs; a distance encoder of
    // two layers to 24; a k encoder of one layer to 4; and a decoder of three layers to 1. Every
    // layer but the last is followed by LeakyReLU.
    struct ProbeEstimatorImpl : torch::nn::Module
    {
        int dim, subspaces;
        // In the order ProbeEstimator creates them, so that they draw the same initial weights.
        torch::nn::Conv1d conv;
        torch::nn::Linear query1, query2, distance1, distance2, k1, decoder1, decoder2, decoder3;

        ProbeEstimatorImpl(int dim, int subspaces, int distance_features, int kernel) : dim(dim), subspaces(subspaces), conv(register_module("conv", torch::nn::Conv1d(torch::nn::Conv1dOptions(1, 1, kernel)))), query1(register_module("query1", torch::nn::Linear((dim / subspaces - kernel + 1) * subspaces / 2, 64))), query2(register_module("query2", torch::nn::Linear(64, 32))), distance1(register_module("distance1", torch::nn::Linear(distance_features, 64))), distance2(register_module("distance2", torch::nn::Linear(64, 24))), k1(register_module("k1", torch::nn::Linear(1, 4))), decoder1(register_module("decoder1", torch::nn::Linear(32 + 24 + 4, 64))), decoder2(register_module("decoder2", torch::nn::Linear(64, 32))), decoder3(register_module("decoder3", torch::nn::Linear(32, 1))) {}

        // ProbeEstimator.forward, operation by operation.
        torch::Tensor forward(const torch::Tensor &query, const torch::Tensor &k, const torch::Tensor &distance)
        {
            auto leaky = [](const torch::Tensor &x) { return torch::leaky_relu(x, 0.01); };
            // QueryEmb: each sub-vector's convolution, pooled in pairs, appended in turn.
            const int sub = dim / subspaces;
            const auto input = query.unsqueeze(1);
            auto encode = [&](int start) { return leaky(torch::avg_pool1d(conv(input.slice(2, start, start + sub)), {2}, {2}, {0}, false, true)); };
            auto encoded = encode(0);
            for (int start = sub; start < dim; start += sub)
                encoded = torch::cat({encoded, encode(start)}, 2);
            const auto query_embedding = leaky(query2(leaky(query1(encoded.squeeze(1)))));
            const auto distance_embedding = leaky(distance2(leaky(distance1(distance))));
            const auto k_embedding = leaky(k1(k));
            return decoder3(leaky(decoder2(leaky(decoder1(torch::cat({query_embedding, distance_embedding, k_embedding}, 1))))));
        }
    };
    TORCH_MODULE(ProbeEstimator);

    // The model's inputs and targets for some rows: the trainer's npz split (dataPreprocess.py).
    struct Split
    {
        int64_t count = 0;
        torch::Tensor query, k, distance, target;
    };

    // Trains PCE-Net on `rows_file` (endor_pce.hpp's training.bin: per learning query its label, k,
    // the `distance_features` distance features and the query of `dim` dimensions) and writes it to
    // `directory`. The settings are PCE_* in METHOD_SETTINGS: `requested_subspaces` becomes the
    // nearest count that divides `dim` into even sub-vectors of at least 4 (the smaller on ties),
    // as the query encoder's layer sizes need. `threads` are PyTorch's.
    inline void train_net(const endor::fs::path &rows_file, int dim, int distance_features, int requested_subspaces, int epochs, int batch_size, const std::string &learning_rate_text, double holdout, int seed, int threads, const endor::fs::path &directory)
    {
        const double learning_rate = endor::parse_real(learning_rate_text);
        endor::require(dim > 0 && epochs > 0 && batch_size > 0 && learning_rate > 0 && holdout > 0 && holdout < 1 && seed >= 0 && threads > 0, "Invalid PCE-Net training settings");
        // As run.py: a 3-wide convolution, Adam at weight decay 0.001, the learning rate halved every
        // 20 epochs, and 30 epochs of patience.
        const int kernel = 3, patience = 30;
        const double weight_decay = 0.001;

        int subspaces = 0;
        for (int m = 1; m <= dim; ++m)
            if (dim % m == 0 && dim / m % 2 == 0 && dim / m >= 4 && (subspaces == 0 || std::abs(m - requested_subspaces) < std::abs(subspaces - requested_subspaces)))
                subspaces = m;
        endor::require(subspaces > 0, "No sub-space count suits dimension " + std::to_string(dim));
        std::cout << "PCE-Net: " << subspaces << " sub-spaces of " << dim / subspaces << " dimensions (requested " << requested_subspaces << ")" << std::endl;

        // The rows: label, k, distance features, query.
        std::ifstream in(rows_file, std::ios::binary);
        int header[2] = {0, 0};
        in.read(reinterpret_cast<char *>(header), sizeof(header));
        const int count = header[0], width = header[1];
        endor::require(bool(in) && count > 1 && width == 2 + distance_features + dim, "Invalid PCE-IVFPQ training rows " + rows_file.string());
        std::vector<float> rows(size_t(count) * width);
        in.read(reinterpret_cast<char *>(rows.data()), rows.size() * sizeof(float));
        endor::require(bool(in), "Truncated PCE-IVFPQ training rows " + rows_file.string());
        auto row = [&](int64_t i) { return rows.data() + size_t(i) * width; };

        // The held-out rows come first in the permutation, the training rows after them.
        const auto order = endor::numpy_default_rng_permutation(count, uint64_t(seed));
        const int64_t held_out = std::max<int64_t>(1, int64_t(std::nearbyint(holdout * count)));
        endor::require(held_out < count, "PCE-Net needs training rows besides the held-out ones");

        // The inputs, in dataPreprocess.py's order: the query's dimensions, k, the distance features.
        // Each is normalized by its mean and standard deviation on the training rows, or by 1 if it
        // never varies there.
        const int inputs = dim + 1 + distance_features;
        auto input = [&](int64_t i, int c) { return c < dim ? row(i)[2 + distance_features + c] : c == dim ? row(i)[1] : row(i)[2 + c - dim - 1]; };
        std::vector<double> means(inputs), deviations(inputs);
        std::vector<float> normalized(size_t(count) * inputs), column(count - held_out);
        for (int c = 0; c < inputs; ++c)
        {
            for (int64_t t = held_out; t < count; ++t)
                column[t - held_out] = input(order[t], c);
            auto [mean, deviation] = endor::numpy_mean_deviation(column);
            if (deviation == 0)
                deviation = 1;
            means[c] = mean;
            deviations[c] = deviation;
            for (int64_t i = 0; i < count; ++i)
                normalized[size_t(i) * inputs + c] = (input(i, c) - mean) / deviation;
        }
        // The rows of a split, in the permutation's order from `first`.
        auto split = [&](int64_t first, int64_t size)
        {
            Split part;
            part.count = size;
            part.query = torch::empty({size, dim});
            part.k = torch::empty({size, 1});
            part.distance = torch::empty({size, distance_features});
            part.target = torch::empty({size, 1});
            for (int64_t t = 0; t < size; ++t)
            {
                const float *values = normalized.data() + size_t(order[first + t]) * inputs;
                std::copy(values, values + dim, part.query.data_ptr<float>() + t * dim);
                part.k.data_ptr<float>()[t] = values[dim];
                std::copy(values + dim + 1, values + inputs, part.distance.data_ptr<float>() + t * distance_features);
                part.target.data_ptr<float>()[t] = row(order[first + t])[0];
            }
            return part;
        };
        const Split validation = split(0, held_out), training = split(held_out, count - held_out);

        endor::ENDORTorchThreads torch_threads(threads);
        torch::manual_seed(uint64_t(seed));
        ProbeEstimator model(dim, subspaces, distance_features, kernel);
        const auto parameters = model->parameters();

        // utils.our_loss: the absolute error, weighted 0.4 above the label and 0.6 below.
        auto our_loss = [](const torch::Tensor &predictions, const torch::Tensor &labels)
        {
            const double gamma = 0.4;
            const auto error = torch::abs(predictions - labels);
            return torch::mean(torch::where(predictions - labels > 0, gamma * error, (1 - gamma) * error));
        };
        // One pass of a DataLoader with shuffle=True over a split: its iterator draws a seed from the
        // global generator (unused here), then its RandomSampler draws the seed of the generator
        // that shuffles the rows.
        auto shuffle = [](int64_t size)
        {
            torch::empty({}, torch::kInt64).random_();
            const int64_t sampler_seed = torch::empty({}, torch::kInt64).random_().item<int64_t>();
            auto generator = at::detail::createCPUGenerator();
            generator.set_current_seed(uint64_t(sampler_seed));
            return torch::randperm(size, generator, torch::kInt64);
        };
        auto batches = [&](const Split &part) { return (part.count + batch_size - 1) / batch_size; };
        auto batch = [&](const Split &part, const torch::Tensor &permutation, int64_t b)
        {
            const auto selected = permutation.slice(0, b * batch_size, std::min(part.count, (b + 1) * batch_size));
            return std::array<torch::Tensor, 4>{part.query.index_select(0, selected), part.k.index_select(0, selected), part.distance.index_select(0, selected), part.target.index_select(0, selected)};
        };

        endor::ENDORAdam adam(parameters, learning_rate, weight_decay);

        double best_loss = std::numeric_limits<double>::infinity();
        int best_epoch = -1, not_improved = 0, epochs_run = 0;
        std::vector<torch::Tensor> best;
        for (int epoch = 0; epoch < epochs; ++epoch)
        {
            epochs_run = epoch + 1;
            // Training, in shuffled batches. As the trainer, a batch whose loss is exactly 0 is
            // skipped, but counts in the average.
            model->train();
            double training_total = 0;
            const auto training_order = shuffle(training.count);
            for (int64_t b = 0; b < batches(training); ++b)
            {
                const auto [query, k, distance, target] = batch(training, training_order, b);
                model->zero_grad(true);
                const auto loss = our_loss(model->forward(query, k, distance), target);
                const double value = loss.item<double>();
                if (value == 0)
                    continue;
                loss.backward();
                adam.step();
                training_total += value;
            }
            const double training_loss = training_total / double(batches(training));
            if ((epoch + 1) % 20 == 0)
                adam.learning_rate *= 0.5;

            // The held-out loss, in shuffled batches too.
            model->eval();
            double validation_total = 0;
            {
                torch::NoGradGuard no_grad;
                const auto validation_order = shuffle(validation.count);
                for (int64_t b = 0; b < batches(validation); ++b)
                {
                    const auto [query, k, distance, target] = batch(validation, validation_order, b);
                    const double value = our_loss(model->forward(query, k, distance), target).item<double>();
                    if (!std::isnan(value))
                        validation_total += value;
                }
            }
            const double validation_loss = validation_total / double(batches(validation));
            std::cout << "PCE-Net epoch " << epoch << ": training loss " << training_loss << ", held-out loss " << validation_loss << std::endl;
            if (training_loss > 1e6 || training_loss < 1e-6)
            {
                std::cout << "PCE-Net: the training loss " << (training_loss > 1e6 ? "exploded" : "vanished") << ", training stops" << std::endl;
                break;
            }
            if (validation_loss < best_loss)
            {
                best_loss = validation_loss;
                best_epoch = epoch;
                not_improved = 0;
                best.clear();
                for (const auto &parameter : parameters)
                    best.push_back(parameter.detach().clone());
            }
            else if (++not_improved == patience)
                break;
        }
        endor::require(best_epoch >= 0, "PCE-Net never reached a finite held-out loss");
        std::cout << "PCE-Net: lowest held-out loss " << best_loss << " at epoch " << best_epoch << " of " << epochs_run << std::endl;
        {
            torch::NoGradGuard no_grad;
            for (size_t p = 0; p < parameters.size(); ++p)
                parameters[p].copy_(best[p]);
        }
        model->eval();

        endor::fs::create_directories(directory);
        auto write = [](std::ofstream &out, const auto *values, size_t size) { out.write(reinterpret_cast<const char *>(values), size * sizeof(*values)); };
        auto write_int = [&](std::ofstream &out, int value) { write(out, &value, 1); };
        auto write_tensor = [&](std::ofstream &out, const torch::Tensor &tensor)
        {
            const auto values = tensor.contiguous();
            write(out, values.data_ptr<float>(), size_t(values.numel()));
        };
        // The weights: the convolution, then the Linear layers in endor_pce.hpp's order.
        {
            std::ofstream out(directory / "pce_net.bin", std::ios::binary);
            write_int(out, int(model->conv->weight.numel()));
            write_tensor(out, model->conv->weight);
            write_tensor(out, model->conv->bias);
            for (const auto &layer : {model->query1, model->query2, model->distance1, model->distance2, model->k1, model->decoder1, model->decoder2, model->decoder3})
            {
                write_int(out, int(layer->weight.size(0)));
                write_int(out, int(layer->weight.size(1)));
                write_tensor(out, layer->weight);
                write_tensor(out, layer->bias);
            }
            endor::require(bool(out), "Cannot write PCE-Net's weights");
        }
        // The normalization: every input's mean, then every input's standard deviation.
        {
            std::ofstream out(directory / "normalization.bin", std::ios::binary);
            write_int(out, inputs);
            write(out, means.data(), means.size());
            write(out, deviations.data(), deviations.size());
            endor::require(bool(out), "Cannot write PCE-Net's normalization");
        }
        // PyTorch's predictions on the first 64 held-out rows, after their raw inputs (k, the
        // distance features, the query), for inspecting the trained model.
        {
            const int64_t reference_rows = std::min<int64_t>(64, held_out);
            torch::Tensor predictions;
            {
                torch::NoGradGuard no_grad;
                const auto selected = torch::arange(reference_rows, torch::kInt64);
                predictions = model->forward(validation.query.index_select(0, selected), validation.k.index_select(0, selected), validation.distance.index_select(0, selected)).contiguous();
            }
            std::ofstream out(directory / "reference.bin", std::ios::binary);
            write_int(out, int(reference_rows));
            write_int(out, width);
            for (int64_t t = 0; t < reference_rows; ++t)
            {
                write(out, row(order[t]) + 1, size_t(width - 1));
                write(out, predictions.data_ptr<float>() + t, 1);
            }
            endor::require(bool(out), "Cannot write PCE-Net's reference predictions");
        }
        // Written last: the model is complete.
        std::ofstream meta(directory / "meta.txt");
        meta << "dim " << dim << "\nsubspaces " << subspaces << "\nrequested_subspaces " << requested_subspaces << "\nkernel " << kernel << "\ndistance_features " << distance_features << "\ntraining_rows " << training.count << "\nholdout_rows " << held_out << "\nepochs " << epochs << "\nbatch_size " << batch_size << "\nlearning_rate " << learning_rate_text << "\nseed " << seed << "\n";
        endor::require(bool(meta), "Cannot write PCE-Net's description");
    }
} // namespace pce
