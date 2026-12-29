#include "DeclarativeRecall.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace faiss {

// DeclarativeRecallDataManager
DeclarativeRecallDataManager::DeclarativeRecallDataManager() {}

DeclarativeRecallDataManager::DeclarativeRecallDataManager(
    float* distances,
    idx_t* labels,
    idx_t* gt,
    idx_t nq,
    idx_t d,
    idx_t k,
    const float* queries,
    char* log_filename)
    : distances(distances),
      labels(labels),
      gt(gt),
      nq(nq),
      k(k),
      d(d),
      queries(queries),
      log_filename(log_filename) {}

double DeclarativeRecallDataManager::elapsed_secs() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return tv.tv_sec + tv.tv_usec * 1e-6;
}

float DeclarativeRecallDataManager::get_avg_dist_of_query(idx_t q_id) {
  float sum = 0;
  for (idx_t i = 0; i < k; i++) {
    sum += distances[q_id * k + i];
  }
  return sum / k;
}

float DeclarativeRecallDataManager::get_nearest_dist_of_query(idx_t q_id) {
  float min_dist = std::numeric_limits<float>::max();
  for (idx_t i = 0; i < k; i++) {
    if (distances[q_id * k + i] < min_dist)
      min_dist = distances[q_id * k + i];
  }
  return min_dist;
}

float DeclarativeRecallDataManager::get_furthest_dist_of_query(idx_t q_id) {
  float max_dist = std::numeric_limits<float>::lowest();
  for (idx_t i = 0; i < k; i++) {
    if (distances[q_id * k + i] > max_dist)
      max_dist = distances[q_id * k + i];
  }
  return max_dist;
}

float DeclarativeRecallDataManager::get_recallk(idx_t query_idx) {
  std::unordered_set<idx_t> gt_set(
      gt + query_idx * k, gt + (query_idx + 1) * k);
  int matches = 0;

  for (int j = 0; j < k; ++j) {
    if (gt_set.count(labels[query_idx * k + j])) {
      matches++;
    }
  }

  float recall = (float)matches / (float)k;
  return recall;
}

float DeclarativeRecallDataManager::get_variance_of_query(idx_t q_id) {
  float sum = 0;
  float sum_of_squares = 0;

  for (idx_t i = 0; i < k; i++) {
    float dist = distances[q_id * k + i];
    sum += dist;
    sum_of_squares += dist * dist;
  }

  float mean = sum / k;

  return (sum_of_squares / k) - (mean * mean);
}

float DeclarativeRecallDataManager::get_percentile_of_query(idx_t q_id, float percentile) {
  std::vector<float> query_distances(static_cast<size_t>(k));

  for (idx_t i = 0; i < k; i++) {
    query_distances[static_cast<size_t>(i)] = distances[q_id * k + i];
  }

  idx_t idx = static_cast<idx_t>(percentile * (k - 1));

  std::nth_element(
      query_distances.begin(),
      query_distances.begin() + idx,
      query_distances.end());

  return query_distances[static_cast<size_t>(idx)];
}

// DeclarativeRecallDataCollectorHNSW
DeclarativeRecallDataCollectorHNSW::DeclarativeRecallDataCollectorHNSW() {}

// DeclarativeRecallDataCollectorIVF
void DeclarativeRecallDataCollectorIVF::init_log_file() {
  if (!dataManager->log_filename) {
    return;
  }

  log_file = fopen(dataManager->log_filename, "w");
  if (!log_file) {
    perror("Error opening recall data log file");
    exit(1);
  }

  fprintf(log_file, "qid,");

  if (dataManager->use_query_dim_features && !dataManager->query_dim_features.empty()) {
    for (int i = 0; i < dataManager->total_query_dim_features; i++) {
      fprintf(log_file, "%s,", dataManager->query_dim_features_names[i]);
    }
  }

  fprintf(log_file, "step,");
  fprintf(log_file, "dists,");
  fprintf(log_file, "elaps_ms,");
  fprintf(log_file, "inserts,");

  fprintf(log_file, "first_nn_dist,");
  fprintf(log_file, "curr_centroid_dist,");

  fprintf(log_file, "nn_dist,");
  fprintf(log_file, "avg_dist,");
  fprintf(log_file, "furthest_dist,");

  fprintf(log_file, "percentile_25,");
  fprintf(log_file, "percentile_50,");
  fprintf(log_file, "percentile_75,");

  fprintf(log_file, "variance,");

  fprintf(log_file, "feats_collect_time_ms,");

  // Target
  fprintf(log_file, "r\n");
}

void DeclarativeRecallDataCollectorIVF::close_log_file() {
  if (log_file) {
    fclose(log_file);
  }
}

void DeclarativeRecallDataCollectorHNSW::init_log_file() {
  if (!data_manager->log_filename) {
    return;
  }

  log_file = fopen(data_manager->log_filename, "w");
  if (!log_file) {
    // printf("Error opening recall data log file %s\n",
    // dataManager->log_filename);
    perror("Error opening recall data log file");
    exit(1);
  }

  fprintf(log_file, "qid,");

  //
  if (data_manager->use_query_dim_features && !data_manager->query_dim_features.empty()) {
    for (int i = 0; i < data_manager->total_query_dim_features; i++) {
      fprintf(log_file, "%s,", data_manager->query_dim_features_names[i]);
    }
  }

  fprintf(log_file, "step,");
  fprintf(log_file, "dists,");
  fprintf(log_file, "elaps_ms,");
  fprintf(log_file, "inserts,");

  fprintf(log_file, "first_nn_dist,");

  fprintf(log_file, "nn_dist,");
  fprintf(log_file, "avg_dist,");
  fprintf(log_file, "furthest_dist,");

  fprintf(log_file, "percentile_25,");
  fprintf(log_file, "percentile_50,");
  fprintf(log_file, "percentile_75,");

  fprintf(log_file, "variance,");


  fprintf(log_file, "feats_collect_time_ms,");

  // Target
  fprintf(log_file, "r\n");
}

void DeclarativeRecallDataCollectorHNSW::close_log_file() {
  if (log_file) {
    fclose(log_file);
  }
}

std::string DeclarativeRecallDataCollectorHNSW::get_observation_data_str(
    idx_t query_idx,
    int nstep,
    int ndis,
    int total_insertions,
    double elapsed,
    float first_nn_dis,
    float recall_k) {
  std::string observation_data = "";

  if (!log_file || total_insertions < data_manager->k) {
    return observation_data;
  }

  double feature_collection_time_start = data_manager->elapsed_secs();

  observation_data += std::to_string(query_idx) + ",";

  // add the query dims if they are available and precomputed:
  if (data_manager->use_query_dim_features && !data_manager->query_dim_features.empty()) {
    for (int i = 0; i < data_manager->total_query_dim_features; i++) {
      observation_data += std::to_string(data_manager->query_dim_features[query_idx][i]) + ",";
    }
  }

  observation_data += std::to_string(nstep) + ",";
  observation_data += std::to_string(ndis) + ",";
  observation_data += std::to_string(elapsed * 1000) + ",";
  observation_data += std::to_string(total_insertions) + ",";
  observation_data += std::to_string(first_nn_dis) + ",";

  float nn_dist = data_manager->get_nearest_dist_of_query(query_idx);
  float avg_dist = data_manager->get_avg_dist_of_query(query_idx);
  float furthest_dist = data_manager->get_furthest_dist_of_query(query_idx);
  observation_data += std::to_string(nn_dist) + ",";
  observation_data += std::to_string(avg_dist) + ",";
  observation_data += std::to_string(furthest_dist) + ",";

  float perc_25 = data_manager->get_percentile_of_query(query_idx, 0.25);
  float perc_50 = data_manager->get_percentile_of_query(query_idx, 0.50);
  float perc_75 = data_manager->get_percentile_of_query(query_idx, 0.75);
  observation_data += std::to_string(perc_25) + ",";
  observation_data += std::to_string(perc_50) + ",";
  observation_data += std::to_string(perc_75) + ",";

  float variance = data_manager->get_variance_of_query(query_idx);
  observation_data += std::to_string(variance) + ",";


  double feature_collection_time_end = data_manager->elapsed_secs();
  double feature_collection_time =
      (feature_collection_time_end - feature_collection_time_start) *
      1000;
  observation_data += std::to_string(feature_collection_time) + ",";

  observation_data += std::to_string(recall_k) + "\n";

  return observation_data;
}

void DeclarativeRecallDataCollectorHNSW::flush_all_observations_to_log(std::string* observations, int n) {
  if (!log_file) {
    return;
  }

  for (int i = 0; i < n; i++) {
    fprintf(log_file, "%s", observations[i].c_str());
  }
}

}  // namespace faiss
