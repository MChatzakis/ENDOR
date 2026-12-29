#pragma once

#include "visited_list_pool.h"
#include "hnswlib.h"
#include "adsampling.h"
#ifndef NO_LIGHTGBM
#include "early_termination.h"
#endif
#include <atomic>
#include <random>
#include<stack>
#include <stdlib.h>
#include <assert.h>
#include <unordered_set>
#include <list>
#include<set>
#include <boost/unordered/unordered_map.hpp>
#include <boost/pending/disjoint_sets.hpp>
#include <immintrin.h>   // 为了确保有 popcnt 指令（-mpopcnt）
#include <limits>


using namespace std;
using namespace adsampling;

using UF_SET = boost::disjoint_sets< boost::associative_property_map< boost::unordered_map<int, int> >, boost::associative_property_map< boost::unordered_map<int, int> > >;


namespace hnswlib {
    #ifdef DEEP_QUERY
        std::vector<int>indegrees_;
        std::vector<int>hop_cnt;
        std::vector<float>hop_distance;
    #endif
    #include<random>
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(0.5, 1.0);
    double alpha = 1.1;

    typedef unsigned int tableint;
    typedef unsigned int linklistsizeint;

    // Structure to track search trajectory at each step
    template<typename dist_t>
    struct TrajectoryStep {
        int step_number;           // The step number (each candidate_set.pop())
        dist_t current_dist;       // Distance of the popped node to query
        dist_t best_dist;          // Best distance in top_candidates
        dist_t top_k_avg_dist;     // Average distance of top-k candidates
        int ndc;                   // Number of distance computations so far
        int top_k_size;            // Current size of top_candidates
    };

    template<typename dist_t>
    class HierarchicalNSW : public AlgorithmInterface<dist_t> {
    public:
        static const tableint max_update_element_locks = 65536;
        HierarchicalNSW(SpaceInterface<dist_t> *s) {
        }

        HierarchicalNSW(SpaceInterface<dist_t> *s, const std::string &location, bool nmslib = false, size_t max_elements=0) {
            loadIndex(location, s, max_elements);
        }

        HierarchicalNSW(SpaceInterface<dist_t> *s, size_t max_elements, size_t M = 16, size_t ef_construction = 200, size_t random_seed = 100) :
                link_list_locks_(max_elements), link_list_update_locks_(max_update_element_locks), element_levels_(max_elements) {
            max_elements_ = max_elements;

            num_deleted_ = 0;
            data_size_ = s->get_data_size();
            fstdistfunc_ = s->get_dist_func();
            dist_func_param_ = s->get_dist_func_param();
            M_ = M;
            maxM_ = M_;
            maxM0_ = M_ * 2;
            ef_construction_ = std::max(ef_construction,M_);
            ef_ = 10;

            level_generator_.seed(random_seed);
            update_probability_generator_.seed(random_seed + 1);

            size_links_level0_ = maxM0_ * sizeof(tableint) + sizeof(linklistsizeint);
            size_data_per_element_ = size_links_level0_ + data_size_ + sizeof(labeltype);
            offsetData_ = size_links_level0_;
            label_offset_ = size_links_level0_ + data_size_;
            offsetLevel0_ = 0;

            data_level0_memory_ = (char *) malloc(max_elements_ * size_data_per_element_);
            if (data_level0_memory_ == nullptr)
                throw std::runtime_error("Not enough memory");

            cur_element_count = 0;

            visited_list_pool_ = new VisitedListPool(1, max_elements);

            //initializations for special treatment of the first node
            enterpoint_node_ = -1;
            maxlevel_ = -1;

            linkLists_ = (char **) malloc(sizeof(void *) * max_elements_);
            if (linkLists_ == nullptr)
                throw std::runtime_error("Not enough memory: HierarchicalNSW failed to allocate linklists");
            size_links_per_element_ = maxM_ * sizeof(tableint) + sizeof(linklistsizeint);
            mult_ = 1 / log(1.0 * M_);
            revSize_ = 1.0 / mult_;
        }

        struct CompareByFirst {
            constexpr bool operator()(std::pair<dist_t, tableint> const &a,
                                      std::pair<dist_t, tableint> const &b) const noexcept {
                return a.first < b.first;
            }
        };

        ~HierarchicalNSW() {

            free(data_level0_memory_);
            for (tableint i = 0; i < cur_element_count; i++) {
                if (element_levels_[i] > 0)
                    free(linkLists_[i]);
            }
            free(linkLists_);
            delete visited_list_pool_;
        }

        size_t max_elements_;
        size_t cur_element_count;
        size_t size_data_per_element_;
        size_t size_links_per_element_;
        size_t num_deleted_;

        size_t M_;
        size_t maxM_;
        size_t maxM0_;
        size_t ef_construction_;

        double mult_, revSize_;
        int maxlevel_;


        VisitedListPool *visited_list_pool_;
        std::mutex cur_element_count_guard_;

        std::vector<std::mutex> link_list_locks_;

        // Locks to prevent race condition during update/insert of an element at same time.
        // Note: Locks for additions can also be used to prevent this race condition if the querying of KNN is not exposed along with update/inserts i.e multithread insert/update/query in parallel.
        std::vector<std::mutex> link_list_update_locks_;
        tableint enterpoint_node_;

        size_t size_links_level0_;
        size_t offsetData_, offsetLevel0_;

        char *data_level0_memory_;
        char **linkLists_;
        std::vector<int> element_levels_;

        size_t data_size_;

        size_t label_offset_;
        DISTFUNC<dist_t> fstdistfunc_;
        void *dist_func_param_;
        std::unordered_map<labeltype, tableint> label_lookup_;  // external label -> internal id

        std::default_random_engine level_generator_;
        std::default_random_engine update_probability_generator_;


        inline labeltype getExternalLabel(tableint internal_id) const {
            labeltype return_label;
            memcpy(&return_label,(data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_), sizeof(labeltype));
            return return_label;
        }

        inline tableint getInternalId(labeltype label) const {
            tableint label_c;
            auto search = label_lookup_.find(label);
            if (search == label_lookup_.end() || isMarkedDeleted(search->second)) {
                throw std::runtime_error("Label not found");
            }
            label_c = search->second;
            return label_c;
        }

        inline void setExternalLabel(tableint internal_id, labeltype label) const {
            memcpy((data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_), &label, sizeof(labeltype));
        }

        inline labeltype *getExternalLabeLp(tableint internal_id) const {
            return (labeltype *) (data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_);
        }

        inline char *getDataByInternalId(tableint internal_id) const {
            return (data_level0_memory_ + internal_id * size_data_per_element_ + offsetData_);
        }

        int getRandomLevel(double reverse_size) {
            std::uniform_real_distribution<double> distribution(0.0, 1.0);
            double r = -log(distribution(level_generator_)) * reverse_size;
            return (int) r;
        }


        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
        searchBaseLayer(tableint ep_id, const void *data_point, int layer) {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> candidateSet;

            //std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
            //std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidateSet;

            dist_t lowerBound;
            if (!isMarkedDeleted(ep_id)) {
                dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
                top_candidates.emplace(dist, ep_id);
                lowerBound = dist;
                candidateSet.emplace(-dist, ep_id);
            } else {
                lowerBound = std::numeric_limits<dist_t>::max();
                candidateSet.emplace(-lowerBound, ep_id);
            }
            visited_array[ep_id] = visited_array_tag;

            while (!candidateSet.empty()) {
                std::pair<dist_t, tableint> curr_el_pair = candidateSet.top();
                if ((-curr_el_pair.first) > lowerBound && top_candidates.size() == ef_construction_) {
                    break;
                }
                candidateSet.pop();

                tableint curNodeNum = curr_el_pair.second;

                std::unique_lock <std::mutex> lock(link_list_locks_[curNodeNum]);

                int *data;// = (int *)(linkList0_ + curNodeNum * size_links_per_element0_);
                if (layer == 0) {
                    data = (int*)get_linklist0(curNodeNum);
                } else {
                    data = (int*)get_linklist(curNodeNum, layer);
//                    data = (int *) (linkLists_[curNodeNum] + (layer - 1) * size_links_per_element_);
                }
                size_t size = getListCount((linklistsizeint*)data);
                tableint *datal = (tableint *) (data + 1);
#ifdef USE_SSE
                _mm_prefetch((char *) (visited_array + *(data + 1)), _MM_HINT_T0);
                _mm_prefetch((char *) (visited_array + *(data + 1) + 64), _MM_HINT_T0);
                _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
                _mm_prefetch(getDataByInternalId(*(datal + 1)), _MM_HINT_T0);
#endif

                for (size_t j = 0; j < size; j++) {
                    tableint candidate_id = *(datal + j);
//                    if (candidate_id == 0) continue;
#ifdef USE_SSE
                    _mm_prefetch((char *) (visited_array + *(datal + j + 1)), _MM_HINT_T0);
                    _mm_prefetch(getDataByInternalId(*(datal + j + 1)), _MM_HINT_T0);
#endif
                    if (visited_array[candidate_id] == visited_array_tag) continue;
                    visited_array[candidate_id] = visited_array_tag;
                    char *currObj1 = (getDataByInternalId(candidate_id));

                    dist_t dist1 = fstdistfunc_(data_point, currObj1, dist_func_param_);
                    if (top_candidates.size() < ef_construction_ || lowerBound > dist1) {
                        candidateSet.emplace(-dist1, candidate_id);
#ifdef USE_SSE
                        _mm_prefetch(getDataByInternalId(candidateSet.top().second), _MM_HINT_T0);
#endif

                        if (!isMarkedDeleted(candidate_id))
                            top_candidates.emplace(dist1, candidate_id);

                        if (top_candidates.size() > ef_construction_)
                            top_candidates.pop();

                        if (!top_candidates.empty())
                            lowerBound = top_candidates.top().first;
                    }
                }
            }
            visited_list_pool_->releaseVisitedList(vl);

            return top_candidates;
        }

        mutable std::atomic<long> metric_distance_computations;
        mutable std::atomic<long> metric_hops;
#ifdef DEEP_QUERY
        template <bool has_deletions, bool collect_metrics=false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerST_DEEP_QUERY(tableint ep_id, const void *data_point, size_t ef, size_t k,
        std::unordered_map<tableint, dist_t> gt) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            // top_candidates - the result set R
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates, topk;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;
            std::unordered_map<tableint, tableint>parent_map;
            parent_map[ep_id]  = ep_id;

            dist_t lowerBound;
            dist_t topk_dist;
            // Insert the entry point to the result and search set with its exact distance as a key. 
            if (!has_deletions || !isMarkedDeleted(ep_id)) {
#ifdef COUNT_DIST_TIME
                StopW stopw = StopW();
#endif
#ifndef ED2IP
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
#else
            dist_t dist = hnswlib::L2Sqr_by_IP(data_point, getDataByInternalId(ep_id), getExternalLabel(ep_id), dist_func_param_);
#endif

#ifdef COUNT_DIST_TIME
                adsampling::distance_time += stopw.getElapsedTimeMicro();
#endif          
                adsampling::tot_dist_calculation++;
                adsampling::tot_full_dist ++;
                lowerBound = dist;
                topk_dist = dist;
                top_candidates.emplace(dist, ep_id);
                topk.emplace(dist, ep_id);
                candidate_set.emplace(-dist, ep_id);
            } 
            else {
                lowerBound = std::numeric_limits<dist_t>::max();
                candidate_set.emplace(-lowerBound, ep_id);
            }

            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;
            int cur_hop = 0;
            int cnt_dist = 1;

            cout << "#hop\tInd\t\tOutd\tDist2Q\tLB\t\tBSF\t\tparent\tDist2P\t\tid\tlabel\trecall\tNDC" << endl;

            // Iteratively generate candidates and conduct DCOs to maintain the result set R.
            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                // When the smallest object in S has its distance larger than the largest in R, terminate the algorithm.
                if ((-current_node_pair.first) > lowerBound && (top_candidates.size() == ef || has_deletions == false)) {
                    break;
                }
                candidate_set.pop();

                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);
                if(collect_metrics){
                    metric_hops++;
                    metric_distance_computations+=size;
                }
                ++cur_hop;
                cout << setprecision(4) << fixed;
                cout << cur_hop << "\t\t" << indegrees_[current_node_id] << "\t\t" << size << "    \t"
                << -current_node_pair.first << "\t" << lowerBound << "\t" << topk_dist << "\t" 
                << parent_map[current_node_id] << "\t"
                << fstdistfunc_(getDataByInternalId(current_node_id), getDataByInternalId(parent_map[current_node_id]), dist_func_param_) << "\t"
                << current_node_id << "\t" << getExternalLabel(current_node_id);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        cnt_visit ++;
                        visited_array[candidate_id] = visited_array_tag;

                        // Conduct DCO with FDScanning wrt the N_ef th NN: 
                        // (1) calculate its exact distance 
                        // (2) compare it with the N_ef th distance (i.e., lowerBound)
                        char *currObj1 = (getDataByInternalId(candidate_id));
#ifdef COUNT_DIST_TIME
                        StopW stopw = StopW();
#endif
#ifndef ED2IP
            dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
#else
            dist_t dist = hnswlib::L2Sqr_by_IP(data_point, currObj1, getExternalLabel(candidate_id), dist_func_param_);
#endif
#ifdef COUNT_DIST_TIME
                        adsampling::distance_time += stopw.getElapsedTimeMicro();
#endif                  
                        adsampling::tot_full_dist ++;
                        cnt_dist++;
                        if (top_candidates.size() < ef || lowerBound > dist) {                      
                            candidate_set.emplace(-dist, candidate_id);
                            parent_map[candidate_id] = current_node_id;
                            if (!has_deletions || !isMarkedDeleted(candidate_id)){
                                top_candidates.emplace(dist, candidate_id);
                                topk.emplace(dist, candidate_id);
                            }
                            if (top_candidates.size() > ef)
                                top_candidates.pop();
                            if(topk.size() > k)
                                topk.pop();
                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                            if(!topk.empty())
                                topk_dist = topk.top().first;
                        }
                    }
                }

                {
                    vector<std::pair<dist_t, tableint>> tmp;
                    while(!topk.empty()){
                        tmp.push_back(topk.top());
                        topk.pop();
                    }
                    int recall = 0;
                    for(int i = tmp.size() - 1; i >= 0; i--){
                        topk.push(tmp[i]);
                        if(gt.find(tmp[i].second) != gt.end()){
                            recall++;
                        }
                    }
                    cout << "\t" << recall << "\t" << cnt_dist << endl;
                }


            }
            adsampling::tot_dist_calculation += cnt_visit;
            visited_list_pool_->releaseVisitedList(vl);
            return top_candidates;
        }

        template <bool has_deletions, bool collect_metrics=false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerST_STAT_QUERY(tableint ep_id, const void *data_point, size_t ef, size_t k) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            // top_candidates - the result set R
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates, topk;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;
            std::unordered_map<tableint, tableint>parent_map;
            parent_map[ep_id]  = ep_id;

            dist_t lowerBound;
            dist_t topk_dist;
            // Insert the entry point to the result and search set with its exact distance as a key. 
            if (!has_deletions || !isMarkedDeleted(ep_id)) {
#ifdef COUNT_DIST_TIME
                StopW stopw = StopW();
#endif
#ifndef ED2IP
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
#else
            dist_t dist = hnswlib::L2Sqr_by_IP(data_point, getDataByInternalId(ep_id), getExternalLabel(ep_id), dist_func_param_);
#endif

#ifdef COUNT_DIST_TIME
                adsampling::distance_time += stopw.getElapsedTimeMicro();
#endif          
                adsampling::tot_dist_calculation++;
                adsampling::tot_full_dist ++;
                lowerBound = dist;
                topk_dist = dist;
                top_candidates.emplace(dist, ep_id);
                topk.emplace(dist, ep_id);
                candidate_set.emplace(-dist, ep_id);
            } 
            else {
                lowerBound = std::numeric_limits<dist_t>::max();
                candidate_set.emplace(-lowerBound, ep_id);
            }

            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;
            int cur_hop = 0;

            // Iteratively generate candidates and conduct DCOs to maintain the result set R.
            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                // When the smallest object in S has its distance larger than the largest in R, terminate the algorithm.
                if ((-current_node_pair.first) > lowerBound && (top_candidates.size() == ef || has_deletions == false)) {
                    break;
                }
                candidate_set.pop();

                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);
                if(collect_metrics){
                    metric_hops++;
                    metric_distance_computations+=size;
                }
                ++cur_hop;
                hop_cnt[current_node_id]++;
                hop_distance.push_back(fstdistfunc_(getDataByInternalId(current_node_id), getDataByInternalId(parent_map[current_node_id]), dist_func_param_));

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        cnt_visit ++;
                        visited_array[candidate_id] = visited_array_tag;

                        // Conduct DCO with FDScanning wrt the N_ef th NN: 
                        // (1) calculate its exact distance 
                        // (2) compare it with the N_ef th distance (i.e., lowerBound)
                        char *currObj1 = (getDataByInternalId(candidate_id));
#ifdef COUNT_DIST_TIME
                        StopW stopw = StopW();
#endif
#ifndef ED2IP
            dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
#else
            dist_t dist = hnswlib::L2Sqr_by_IP(data_point, currObj1, getExternalLabel(candidate_id), dist_func_param_);
#endif
#ifdef COUNT_DIST_TIME
                        adsampling::distance_time += stopw.getElapsedTimeMicro();
#endif                  
                        adsampling::tot_full_dist ++;
                        if (top_candidates.size() < ef || lowerBound > dist) {                      
                            candidate_set.emplace(-dist, candidate_id);
                            parent_map[candidate_id] = current_node_id;
                            if (!has_deletions || !isMarkedDeleted(candidate_id)){
                                top_candidates.emplace(dist, candidate_id);
                            }
                            if (top_candidates.size() > ef)
                                top_candidates.pop();
                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                        }
                    }
                }
            }
            adsampling::tot_dist_calculation += cnt_visit;
            visited_list_pool_->releaseVisitedList(vl);
            return top_candidates;
        }
#endif

        template <bool has_deletions, bool collect_metrics=false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerST(tableint ep_id, const void *data_point, size_t ef, Metric* metric = nullptr) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            // top_candidates - the result set R
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t lowerBound;
            // Insert the entry point to the result and search set with its exact distance as a key. 
            if (!has_deletions || !isMarkedDeleted(ep_id)) {
#ifdef COUNT_DIST_TIME
                StopW stopw = StopW();
#endif
#ifndef ED2IP
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
#else
            dist_t dist = hnswlib::L2Sqr_by_IP(data_point, getDataByInternalId(ep_id), getExternalLabel(ep_id), dist_func_param_);
#endif

#ifdef COUNT_DIST_TIME
                adsampling::distance_time += stopw.getElapsedTimeMicro();
#endif          
                adsampling::tot_dist_calculation++;
                adsampling::tot_full_dist ++;
                if(metric != nullptr)
                    metric->ndc++;
                lowerBound = dist;
                top_candidates.emplace(dist, ep_id);
                candidate_set.emplace(-dist, ep_id);
            } 
            else {
                lowerBound = std::numeric_limits<dist_t>::max();
                candidate_set.emplace(-lowerBound, ep_id);
            }

            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;

            // Iteratively generate candidates and conduct DCOs to maintain the result set R.
            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                // When the smallest object in S has its distance larger than the largest in R, terminate the algorithm.
                if ((-current_node_pair.first) > lowerBound && (top_candidates.size() == ef || has_deletions == false)) {
                    break;
                }
                candidate_set.pop();
                adsampling::tot_hops++;
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);
                if(collect_metrics){
                    metric_hops++;
                    metric_distance_computations+=size;
                }

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        cnt_visit ++;
                        visited_array[candidate_id] = visited_array_tag;

                        // Conduct DCO with FDScanning wrt the N_ef th NN: 
                        // (1) calculate its exact distance 
                        // (2) compare it with the N_ef th distance (i.e., lowerBound)
                        char *currObj1 = (getDataByInternalId(candidate_id));
#ifdef COUNT_DIST_TIME
                        StopW stopw = StopW();
#endif
#ifndef ED2IP
            dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
#else
            dist_t dist = hnswlib::L2Sqr_by_IP(data_point, currObj1, getExternalLabel(candidate_id), dist_func_param_);
#endif
#ifdef COUNT_DIST_TIME
                        adsampling::distance_time += stopw.getElapsedTimeMicro();
#endif                  
                        adsampling::tot_full_dist++;
                        if(metric != nullptr)
                            metric->ndc++;
                        if (top_candidates.size() < ef || lowerBound > dist) {                      
                            candidate_set.emplace(-dist, candidate_id);
                            if (!has_deletions || !isMarkedDeleted(candidate_id))
                                top_candidates.emplace(dist, candidate_id);

                            if (top_candidates.size() > ef)
                                top_candidates.pop();

                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                        }
                        
                    }
                }
            }
            adsampling::tot_dist_calculation += cnt_visit;
            visited_list_pool_->releaseVisitedList(vl);
            return top_candidates;
        }

        // Trajectory-tracking version of searchBaseLayerST
        // Records distance and metrics at each step (each candidate_set.pop())
        template <bool has_deletions, bool collect_metrics=false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerST_WithTrajectory(tableint ep_id, const void *data_point, size_t ef,
                                         std::vector<TrajectoryStep<dist_t>>* trajectory,
                                         Metric* metric = nullptr) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t lowerBound;
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            if(metric != nullptr)
                metric->ndc++;
            lowerBound = dist;
            top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);

            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;
            int step_number = 0;

            // Main search loop - each iteration is a "step"
            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if ((-current_node_pair.first) > lowerBound && (top_candidates.size() == ef || has_deletions == false)) {
                    break;
                }
                candidate_set.pop();  // THIS IS A STEP!

                // Record trajectory for this step
                if (trajectory != nullptr) {
                    TrajectoryStep<dist_t> step;
                    step.step_number = step_number++;
                    step.current_dist = -current_node_pair.first;  // Negate back to positive
                    step.best_dist = top_candidates.empty() ? std::numeric_limits<dist_t>::max() : top_candidates.top().first;
                    step.ndc = (metric != nullptr) ? metric->ndc : 0;
                    step.top_k_size = top_candidates.size();

                    // Calculate average distance of top-k candidates
                    if (!top_candidates.empty()) {
                        auto temp_candidates = top_candidates;
                        dist_t sum_dist = 0;
                        int count = 0;
                        while (!temp_candidates.empty()) {
                            sum_dist += temp_candidates.top().first;
                            temp_candidates.pop();
                            count++;
                        }
                        step.top_k_avg_dist = (count > 0) ? (sum_dist / count) : 0;
                    } else {
                        step.top_k_avg_dist = std::numeric_limits<dist_t>::max();
                    }

                    trajectory->push_back(step);
                }

                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);
                if(collect_metrics){
                    metric_hops++;
                    metric_distance_computations+=size;
                }

                // Enumerate neighbors
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        cnt_visit ++;
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
            dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        if(metric != nullptr)
                            metric->ndc++;
                        if (top_candidates.size() < ef || lowerBound > dist) {
                            candidate_set.emplace(-dist, candidate_id);
                            if (!has_deletions || !isMarkedDeleted(candidate_id))
                                top_candidates.emplace(dist, candidate_id);

                            if (top_candidates.size() > ef)
                                top_candidates.pop();

                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                        }
                    }
                }
            }
            adsampling::tot_dist_calculation += cnt_visit;
            visited_list_pool_->releaseVisitedList(vl);
            return top_candidates;
        }


        void DARTH_dist_feature_computer(std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates, int k,
                                         double *closest, double *furthest,
                                         double *avg, double *median, double *variance, double *perc25, double *perc75) const
        {
            // Validate k and inputs. Set outputs to 0.0 on invalid input and return.
            if (k <= 0)
            {
                *closest = -1.0;
                *furthest = -1.0;
                *avg = -1.0;
                *median = -1.0;
                *variance = -1.0;
                *perc25 = -1.0;
                *perc75 = -1.0;
                return;
            }

            const int total = (int)top_candidates.size();
            if (total == 0)
            {
                *closest = -1.0;
                *furthest = -1.0;
                *avg = -1.0;
                *median = -1.0;
                *variance = -1.0;
                *perc25 = -1.0;
                *perc75 = -1.0;
                return;
            }

            // Extract all distances from the (copied) heap and sort ascending.
            std::vector<dist_t> dists;
            dists.reserve(total);
            while (!top_candidates.empty())
            {
                dists.push_back(top_candidates.top().first);
                top_candidates.pop();
            }

            std::sort(dists.begin(), dists.end()); // ascending: smallest first

            // Compute statistics over the top-final_k smallest distances, where final_k = min(k, total)
            int final_k = std::min(k, total);

            *closest = static_cast<double>(dists[0]);
            *furthest = static_cast<double>(dists[final_k - 1]);

            double sum = 0.0;
            for (int i = 0; i < final_k; ++i)
                sum += static_cast<double>(dists[i]);
            double avgv = sum / final_k;
            *avg = avgv;

            // median over first final_k elements
            double med = 0.0;
            if (final_k % 2 == 1)
                med = static_cast<double>(dists[final_k / 2]);
            else
                med = (static_cast<double>(dists[final_k / 2 - 1]) + static_cast<double>(dists[final_k / 2])) / 2.0;
            *median = med;

            // population variance over the final_k elements
            double sq_sum = 0.0;
            for (int i = 0; i < final_k; ++i)
            {
                double diff = static_cast<double>(dists[i]) - avgv;
                sq_sum += diff * diff;
            }
            *variance = sq_sum / final_k;

            // percentiles: use floor index on (final_k-1) range
            int idx25 = (int)floor((final_k - 1) * 0.25);
            int idx75 = (int)floor((final_k - 1) * 0.75);
            *perc25 = static_cast<double>(dists[idx25]);
            *perc75 = static_cast<double>(dists[idx75]);
            return;
        }

        void LAET_dist_feature_computer(std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates, int k,
                                        double *d_1st, double *d_10th) const
        {
            // Validate k and inputs. Set outputs to 0.0 on invalid input and return.
            if (k <= 0)
            {
                *d_1st = -1.0;
                *d_10th = -1.0;
                return;
            }

            const int total = (int)top_candidates.size();
            if (total == 0)
            {
                *d_1st = -1.0;
                *d_10th = -1.0;
                return;
            }

            // Extract all distances from the (copied) heap and sort ascending.
            std::vector<dist_t> dists;
            dists.reserve(total);
            while (!top_candidates.empty())
            {
                dists.push_back(top_candidates.top().first);
                top_candidates.pop();
            }

            std::sort(dists.begin(), dists.end()); // ascending: smallest first

            // Compute statistics over the top-final_k smallest distances, where final_k = min(k, total)
            *d_1st = static_cast<double>(dists[0]);
            if (total >= 10)
                *d_10th = static_cast<double>(dists[9]);
            else
                *d_10th = static_cast<double>(dists[total - 1]);

            return;
        }

        double calculate_current_recall_at_k(std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates, int k, std::unordered_set<tableint> &groundtruth_set) const
        {
            if (k <= 0 || top_candidates.empty() || groundtruth_set.empty())
            {
                return 0.0;
            }

            // Extract and sort candidates by distance
            std::vector<std::pair<dist_t, tableint>> sorted_candidates;
            sorted_candidates.reserve(top_candidates.size());
            while (!top_candidates.empty())
            {
                sorted_candidates.push_back(top_candidates.top());
                top_candidates.pop();
            }

            // Sort by distance (ascending)
            std::sort(sorted_candidates.begin(), sorted_candidates.end(),
                      [](const auto &a, const auto &b)
                      { return a.first < b.first; });

            // Get top-k neighbors (or less if we don't have k candidates)
            const int final_k = std::min(k, static_cast<int>(sorted_candidates.size()));

            // Count how many of our top-k predictions are in the groundtruth set
            int hits = 0;
            for (int i = 0; i < final_k; i++)
            {
                if (groundtruth_set.count(sorted_candidates[i].second) > 0)
                {
                    hits++;
                }
            }

            // Return recall as hits/k
            return static_cast<double>(hits) / k;
        }

#ifndef NO_LIGHTGBM
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerDARTH(tableint ep_id, const void *data_point, size_t ef, DARTHParameters *darth_params) const
        {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            // local metrics for this specific query (needed for DARTH)
            int ndc = 0;
            int prediction_ndc = 0;
            int nhops = 0;
            int top_candidates_updates = 0;
            dist_t first_nn_dist = std::numeric_limits<dist_t>::max();

            // top_candidates - the result set R
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t lowerBound;
            // Insert the entry point to the result and search set with its exact distance as a key.
            
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            ndc++;
            prediction_ndc++;
            first_nn_dist = dist;
            lowerBound = dist;
            top_candidates.emplace(dist, ep_id);
            top_candidates_updates++;
            candidate_set.emplace(-dist, ep_id);
            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;
            bool inference_mode = darth_params->inference_mode; // when false, we will use the gt to generate DARTH training data
            double target_recall = darth_params->target_recall;
            int ipi = darth_params->ipi;
            int mpi = darth_params->mpi;
            int li = darth_params->logging_frequency; // logging interval
            LGBMPredictor* recall_predictor = darth_params->recall_predictor;
            int query_id = darth_params->query_id;
            FILE *logfile = darth_params->log_file;

            int pi = ipi;
            bool early_termination_flag = false;
            double predicted_recall = 0.0;

            // Iteratively generate candidates and conduct DCOs to maintain the result set R.
            while (!candidate_set.empty())
            {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                // When the smallest object in S has its distance larger than the largest in R, terminate the algorithm.
                if ((-current_node_pair.first) > lowerBound && (top_candidates.size() == ef))
                {
                    break;
                }
                candidate_set.pop();
                nhops++;
                // Fetch the smallest object in S.
                tableint current_node_id = current_node_pair.second;
                int *data = (int *)get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint *)data);
                for (size_t j = 1; j <= size; j++)
                {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag))
                    {
                        cnt_visit++;
                        visited_array[candidate_id] = visited_array_tag;
                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ndc++;
                        prediction_ndc++;
                        // in case of filtering, the first nn in the base layer might be skipped.
                        if (first_nn_dist == std::numeric_limits<dist_t>::max())
                        {
                            first_nn_dist = dist;
                        }
                        if (top_candidates.size() < ef || lowerBound > dist)
                        {
                            candidate_set.emplace(-dist, candidate_id);
                            top_candidates.emplace(dist, candidate_id);
                            top_candidates_updates++;

                            if (top_candidates.size() > ef)
                                top_candidates.pop();

                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                        }

                        // evaluate prediction call with DARTH logic
                        bool train_condition = !inference_mode && ndc % li == 0;
                        bool inference_condition = inference_mode && prediction_ndc % pi == 0;
                        bool enough_k_condition = top_candidates.size() >= darth_params->k;
                        if ((train_condition || inference_condition) && enough_k_condition)
                        {
                            prediction_ndc = 0;

                            int nstep = nhops;
                            int ndis = ndc;
                            int ninserts = top_candidates_updates;
                            double firstNN = first_nn_dist;
                            double closestNN = -1;
                            double furthestNN = -1;
                            double avgNN = -1;
                            double varNN = -1;
                            double medianNN = -1;
                            double perc25NN = -1;
                            double perc75NN = -1;

                            DARTH_dist_feature_computer(top_candidates, darth_params->k,
                                                        &closestNN, &furthestNN,
                                                        &avgNN, &medianNN, &varNN, &perc25NN, &perc75NN);

                            int total_features = 11;
                            const double features[total_features] = {static_cast<double>(nstep),
                                                                     static_cast<double>(ndis),
                                                                     static_cast<double>(ninserts),
                                                                     firstNN, closestNN, furthestNN,
                                                                     avgNN, medianNN, varNN, perc25NN, perc75NN};

                            if (inference_mode)
                            {
                                predicted_recall = recall_predictor->predictSingleRow(features, total_features);
                                // if(predicted_recall < 1){
                                //     cerr<<"here" << endl;
                                // }
                                predicted_recall = std::min(static_cast<double>(1.0f), std::max(static_cast<double>(0.0f), predicted_recall));

                                pi = mpi + (ipi - mpi) * (target_recall - predicted_recall);
                                pi = ((pi + li - 1) / li) * li;

                                if (predicted_recall >= target_recall)
                                {
                                    early_termination_flag = true;
                                    break;
                                }
                            }
                            else
                            {
                                std::unordered_set<tableint> *query_gt_node_ids = darth_params->query_gt_node_ids;
                                if (!query_gt_node_ids)
                                {
                                    throw std::runtime_error("Error: gt is needed for DARTH training data generation!");
                                }

                                double gt_recall = calculate_current_recall_at_k(top_candidates, darth_params->k, *query_gt_node_ids);
                                if (darth_params->output_rows)
                                {
                                    darth_params->output_rows->push_back(DARTHParameters::TrainingRow{
                                        query_id,
                                        nstep,
                                        ndis,
                                        ninserts,
                                        firstNN,
                                        closestNN,
                                        furthestNN,
                                        avgNN,
                                        medianNN,
                                        varNN,
                                        perc25NN,
                                        perc75NN,
                                        gt_recall
                                    });
                                }
                                else
                                {
                                    if (!logfile)
                                    {
                                        throw std::runtime_error("Error: logfile is needed for DARTH training data generation!");
                                    }
                                    fprintf(logfile, "%d,", query_id);
                                    for (int ifeat = 0; ifeat < total_features; ifeat++)
                                    {
                                        fprintf(logfile, "%lf,", features[ifeat]);
                                    }
                                    fprintf(logfile, "%lf\n", gt_recall);
                                }
                            }
                        }
                    }
                }

                if (early_termination_flag)
                    break;
            }
            darth_params->result_ndc = ndc;
            visited_list_pool_->releaseVisitedList(vl);
            // auto gt = darth_params->query_gt_node_ids;
            // vector<int>gt_ids;vector<float>gt_dists;
            // vector<int>ret_ids;vector<float>ret_dists;
            // if (gt != nullptr) {
            //     for (auto it = gt->begin(); it != gt->end(); it++) {
            //         gt_ids.push_back(*it);
            //         char *currObj1 = (getDataByInternalId(*it));
            //         dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
            //         gt_dists.push_back(dist);
            //     }
            //     // sort(gt_dists.begin(), gt_dists.end());
            // }
            // while(top_candidates.size() > darth_params->k){
            //     top_candidates.pop();
            // }
            // while(!top_candidates.empty()){
            //     ret_ids.push_back(top_candidates.top().second);
            //     ret_dists.push_back(top_candidates.top().first);
            //     top_candidates.pop();
            // }
            return top_candidates;
        }

        template <bool has_deletions, bool collect_metrics = false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerLAET(tableint ep_id, const void *data_point, size_t ef, LAETParameters *laet_params, Metric *metric = nullptr) const
        {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            // local metrics for this specific query (needed for DARTH)
            int ndc = 0;
            dist_t first_nn_dist = std::numeric_limits<dist_t>::max();

            // top_candidates - the result set R
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t lowerBound;
            // Insert the entry point to the result and search set with its exact distance as a key.
            if (!has_deletions || !isMarkedDeleted(ep_id))
            {
#ifdef COUNT_DIST_TIME
                StopW stopw = StopW();
#endif
#ifndef ED2IP
                dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
#else
                dist_t dist = hnswlib::L2Sqr_by_IP(data_point, getDataByInternalId(ep_id), getExternalLabel(ep_id), dist_func_param_);
#endif

#ifdef COUNT_DIST_TIME
                adsampling::distance_time += stopw.getElapsedTimeMicro();
#endif
                adsampling::tot_dist_calculation++;
                adsampling::tot_full_dist++;
                if (metric != nullptr)
                    metric->ndc++;

                ndc++;
                first_nn_dist = dist;

                lowerBound = dist;
                top_candidates.emplace(dist, ep_id);

                candidate_set.emplace(-dist, ep_id);
            }
            else
            {
                lowerBound = std::numeric_limits<dist_t>::max();
                candidate_set.emplace(-lowerBound, ep_id);
            }

            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;

            int fam = laet_params->fam; // fixed amount of search
            int predicted_ndc = std::numeric_limits<int>::max();
            double multiplier = laet_params->multiplier;
            LGBMPredictor ndc_predictor = laet_params->ndc_predictor;

            // Iteratively generate candidates and conduct DCOs to maintain the result set R.
            while (!candidate_set.empty())
            {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                // When the smallest object in S has its distance larger than the largest in R, terminate the algorithm.
                if ((-current_node_pair.first) > lowerBound && (top_candidates.size() == ef || has_deletions == false))
                {
                    break;
                }
                candidate_set.pop();
                adsampling::tot_hops++;
                // Fetch the smallest object in S.
                tableint current_node_id = current_node_pair.second;
                int *data = (int *)get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint *)data);
                if (collect_metrics)
                {
                    metric_hops++;
                    metric_distance_computations += size;
                }

                // Enumerate all the neighbors of the object and view them as candidates of KNNs.
                for (size_t j = 1; j <= size; j++)
                {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag))
                    {
                        cnt_visit++;
                        visited_array[candidate_id] = visited_array_tag;

                        // Conduct DCO with FDScanning wrt the N_ef th NN:
                        // (1) calculate its exact distance
                        // (2) compare it with the N_ef th distance (i.e., lowerBound)
                        char *currObj1 = (getDataByInternalId(candidate_id));
#ifdef COUNT_DIST_TIME
                        StopW stopw = StopW();
#endif
#ifndef ED2IP
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
#else
                        dist_t dist = hnswlib::L2Sqr_by_IP(data_point, currObj1, getExternalLabel(candidate_id), dist_func_param_);
#endif
#ifdef COUNT_DIST_TIME
                        adsampling::distance_time += stopw.getElapsedTimeMicro();
#endif
                        adsampling::tot_full_dist++;
                        if (metric != nullptr)
                            metric->ndc++;
                        ndc++;
                        // in case of filtering, the first nn in the base layer might be skipped.
                        if (first_nn_dist == std::numeric_limits<dist_t>::max())
                        {
                            first_nn_dist = dist;
                        }

                        if (top_candidates.size() < ef || lowerBound > dist)
                        {
                            candidate_set.emplace(-dist, candidate_id);
                            if (!has_deletions || !isMarkedDeleted(candidate_id))
                            {
                                top_candidates.emplace(dist, candidate_id);
                            }

                            if (top_candidates.size() > ef)
                                top_candidates.pop();

                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                        }

                        if (ndc == fam)
                        {
                            int total_query_dims = laet_params->dimensions;
                            double *query_dims = new double[total_query_dims];
                            const dist_t *raw_data = static_cast<const dist_t *>(data_point);
                            for (int i = 0; i < total_query_dims; i++)
                            {
                                query_dims[i] = static_cast<double>(raw_data[i]);
                            }

                            double d_start = first_nn_dist;
                            if (d_start == 0)
                                d_start = 1e-10;

                            double d_1st = -1;
                            double d_10th = -1;
                            LAET_dist_feature_computer(top_candidates, laet_params->k, &d_1st, &d_10th);

                            double d_1st_to_d_start = d_1st / d_start;
                            double d_10th_to_d_start = d_10th / d_start;

                            int total_features = total_query_dims + 5;
                            const double features[total_features];

                            for (int i = 0; i < total_query_dims; i++)
                            {
                                features[i] = query_dims[i];
                            }
                            features[total_query_dims + 0] = d_start;
                            features[total_query_dims + 1] = d_1st;
                            features[total_query_dims + 2] = d_10th;
                            features[total_query_dims + 3] = d_1st_to_d_start;
                            features[total_query_dims + 4] = d_10th_to_d_start;

                            predicted_ndc = static_cast<int>(multiplier * ndc_predictor.predictSingleRow(features, total_features));
                        }

                        if (ndc >= predicted_ndc)
                            break;
                    }
                }

                if (ndc >= predicted_ndc)
                    break;
            }
            adsampling::tot_dist_calculation += cnt_visit;
            visited_list_pool_->releaseVisitedList(vl);
            return top_candidates;
        }
#endif // NO_LIGHTGBM


        int
        searchBaseLayer4NDC(tableint ep_id, const void *data_point, size_t ef) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 0, nstep = 0;;

            // top_candidates - the result set R
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t lowerBound;
            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            ndc++;
            lowerBound = dist;
            top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);

            visited_array[ep_id] = visited_array_tag;

            // Iteratively generate candidates and conduct DCOs to maintain the result set R.
            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                // When the smallest object in S has its distance larger than the largest in R, terminate the algorithm.
                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        ndc++;
                        visited_array[candidate_id] = visited_array_tag;

                        // Conduct DCO with FDScanning wrt the N_ef th NN: 
                        // (1) calculate its exact distance 
                        // (2) compare it with the N_ef th distance (i.e., lowerBound)
                        char *currObj1 = (getDataByInternalId(candidate_id));
                    dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        candidate_set.emplace(-dist, candidate_id);

                        if (top_candidates.size() < ef || lowerBound > dist) {                      
                                top_candidates.emplace(dist, candidate_id);

                            if (top_candidates.size() > ef)
                                top_candidates.pop();

                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                        }
                        
                    }
                }
                nstep++;
                if(nstep >= ef) break;
            }
            visited_list_pool_->releaseVisitedList(vl);
            return ndc;
        }


        template <bool has_deletions, bool collect_metrics=false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerSTRandEp(const void *data_point, size_t ef, Metric* metric = nullptr) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            // top_candidates - the result set R
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t lowerBound;
            // Insert the entry point to the result and search set with its exact distance as a key. 
            int ep_num = 100;
            for(int i = 0 ; i < ep_num; i++){
                tableint ep_id = rand() % cur_element_count;
                dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
                if(metric != nullptr)
                    metric->ndc++;
                lowerBound = dist;
                top_candidates.emplace(dist, ep_id);
                if(top_candidates.size() > ef)
                    top_candidates.pop();
                candidate_set.emplace(-dist, ep_id);
                visited_array[ep_id] = visited_array_tag;
            }

            lowerBound = top_candidates.top().first;

            
            int cnt_visit = 0;

            // Iteratively generate candidates and conduct DCOs to maintain the result set R.
            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                // When the smallest object in S has its distance larger than the largest in R, terminate the algorithm.
                if ((-current_node_pair.first) > lowerBound && (top_candidates.size() == ef || has_deletions == false)) {
                    break;
                }
                candidate_set.pop();
                adsampling::tot_hops++;
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);
                if(collect_metrics){
                    metric_hops++;
                    metric_distance_computations+=size;
                }

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        cnt_visit ++;
                        visited_array[candidate_id] = visited_array_tag;

                        // Conduct DCO with FDScanning wrt the N_ef th NN: 
                        // (1) calculate its exact distance 
                        // (2) compare it with the N_ef th distance (i.e., lowerBound)
                        char *currObj1 = (getDataByInternalId(candidate_id));
#ifdef COUNT_DIST_TIME
                        StopW stopw = StopW();
#endif
#ifndef ED2IP
            dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
#else
            dist_t dist = hnswlib::L2Sqr_by_IP(data_point, currObj1, getExternalLabel(candidate_id), dist_func_param_);
#endif
#ifdef COUNT_DIST_TIME
                        adsampling::distance_time += stopw.getElapsedTimeMicro();
#endif                  
                        adsampling::tot_full_dist++;
                        if(metric != nullptr)
                            metric->ndc++;
                        if (top_candidates.size() < ef || lowerBound > dist) {                      
                            candidate_set.emplace(-dist, candidate_id);
                            if (!has_deletions || !isMarkedDeleted(candidate_id))
                                top_candidates.emplace(dist, candidate_id);

                            if (top_candidates.size() > ef)
                                top_candidates.pop();

                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                        }
                        
                    }
                }
            }
            adsampling::tot_dist_calculation += cnt_visit;
            visited_list_pool_->releaseVisitedList(vl);
            return top_candidates;
        }

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerWithPrediction(tableint ep_id, const void *data_point, size_t ef, int ndc_ub, int prediction_moment, Metric *metric = nullptr) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;
            ndc_ub = max(ndc_ub, prediction_moment);
            if(ndc_ub >= cur_element_count){
                ndc_ub = cur_element_count;
            }

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            visited_array[ep_id] = visited_array_tag;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
                candidate_set.pop();
                // Fetch the smallest object in S.
                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs.
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    // if(candidate_id == 526841 || candidate_id == 636110){
                    //     cerr << "debug" << endl;
                    // }
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;
                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ndc++;
                        candidate_set.emplace(-dist, candidate_id);

                        if (top_candidates.size() < ef || top_candidates.top().first > dist) {
                            top_candidates.emplace(dist, candidate_id);
                            if (top_candidates.size() > ef)
                                top_candidates.pop();
                        }
                        if(ndc >= ndc_ub){
                            if (metric != nullptr) metric->ndc = ndc;
                            visited_list_pool_->releaseVisitedList(vl);
                            return top_candidates;
                        }

                    }
                }
            }
            // cerr << "Search converged " << endl;
            // assert(false);
            if (metric != nullptr) metric->ndc = ndc;
            visited_list_pool_->releaseVisitedList(vl);
            return top_candidates;
        }

        template <bool has_deletions, bool collect_metrics=false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerSTNDCUB(tableint ep_id, const void *data_point, size_t ef, Metric* metric, int ndc_ub, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            // top_candidates - the result set R
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t lowerBound;
            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            if(fc){
                fc->dist_start = dist;
            }

                metric->ndc++;
            lowerBound = dist;
            top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);

            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;

            // Iteratively generate candidates and conduct DCOs to maintain the result set R.
            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                // When the smallest object in S has its distance larger than the largest in R, terminate the algorithm.
                if ((-current_node_pair.first) > lowerBound) {
                    break;
                }
                candidate_set.pop();
                adsampling::tot_hops++;
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        cnt_visit ++;
                        visited_array[candidate_id] = visited_array_tag;

                        // Conduct DCO with FDScanning wrt the N_ef th NN: 
                        // (1) calculate its exact distance 
                        // (2) compare it with the N_ef th distance (i.e., lowerBound)
                        char *currObj1 = (getDataByInternalId(candidate_id));
            dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                            metric->ndc++;
                        if (top_candidates.size() < ef || lowerBound > dist) {                      
                            candidate_set.emplace(-dist, candidate_id);
                            if (!has_deletions || !isMarkedDeleted(candidate_id))
                                top_candidates.emplace(dist, candidate_id);

                            if (top_candidates.size() > ef)
                                top_candidates.pop();

                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                        }
                        if(metric->ndc >= ndc_ub){
                            visited_list_pool_->releaseVisitedList(vl);
                            if(fc){
                                // find the smallest and the 10-th smallest element in top_candidates
                                std::vector<dist_t> dists;
                                while(!top_candidates.empty()){
                                    dists.push_back(top_candidates.top().first);
                                    top_candidates.pop();
                                }
                                fc->dist_200DC_1nn = dists.back();
                                fc->dist_200DC_10nn = dists[dists.size() - 10];
                            }
                            return top_candidates;
                        }
                        
                    }
                }
            }
            cerr << " No termination on the ndc, tune up the ef! " << endl;
            assert(false);
            visited_list_pool_->releaseVisitedList(vl);
            return top_candidates;
        }

        void
        searchBaseLayer4DynFeat(tableint ep_id, const void *data_point, int k, int ndc_ub, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            if(fc){
                fc->dist_start = dist;
            }

            int cur_ndc = 1;
            top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            visited_array[ep_id] = visited_array_tag;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                candidate_set.pop();
                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        // cnt_visit ++;
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
            dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++cur_ndc;
                        // if (top_candidates.size() < ef || lowerBound > dist) {                      
                            candidate_set.emplace(-dist, candidate_id);
                            if (top_candidates.size() < k || dist < top_candidates.top().first) {
                                top_candidates.emplace(dist, candidate_id);
                                if (top_candidates.size() > k)
                                    top_candidates.pop();
                            }

                        if(cur_ndc >= ndc_ub){
                            visited_list_pool_->releaseVisitedList(vl);
                            if(fc){
                                // find the smallest and the 10-th smallest element in top_candidates
                                std::vector<dist_t> dists;
                                while(!top_candidates.empty()){
                                    dists.push_back(top_candidates.top().first);
                                    top_candidates.pop();
                                }
                                fc->dist_200DC_1nn = dists.back();
                                fc->dist_200DC_10nn = dists[dists.size() - 10];
                            }
                            return;
                        }
                        
                    }
                }
            }
            cerr << " No termination on the ndc, tune up the ef! " << endl;
            assert(false);
            visited_list_pool_->releaseVisitedList(vl);
        }

        void
        searchBaseLayer4SteinerFeat(tableint ep_id, const void *data_point, int k, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;

            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            int cur_ndc = 1, cur_hop = 0;
            top_candidates.emplace(dist, ep_id);
            visited_array[ep_id] = visited_array_tag;
            std::pair<dist_t, tableint> current_node_pair{dist, ep_id};

            while (true) {
                ++cur_hop;
                tableint current_node_id = current_node_pair.second;
                auto current_dist = current_node_pair.first;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);
                fc->converge_hop_distances.insert(fc->converge_hop_distances.begin(), current_dist);

                int new_id = -1;
                dist_t new_dist = current_dist;
                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
            dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++cur_ndc;
                        if (top_candidates.size() < k || dist < top_candidates.top().first) {
                            top_candidates.emplace(dist, candidate_id);
                            if (top_candidates.size() > k)
                                top_candidates.pop();
                        }

                        if( dist < new_dist){
                            new_dist = dist;
                            new_id = candidate_id;
                        }
                        
                    }
                }
                if(new_id == -1)    break;
                current_node_pair = {new_dist, new_id};
            }

            fc->converge_hop = cur_hop;
            fc->converge_ndc = cur_ndc;
            int nn_size = top_candidates.size();
            fc->converge_nn_dists.resize(nn_size, -1);
            fc->converge_nn_ids.resize(nn_size, -1);
            int i = 0;
            while(top_candidates.size() > 0){
                auto top = top_candidates.top();
                fc->converge_nn_dists[nn_size - i - 1] = top.first;
                fc->converge_nn_ids[nn_size - i - 1] = top.second;
                top_candidates.pop();
                ++i;
            }

            visited_list_pool_->releaseVisitedList(vl);
        }

        bool
        reach_turning_point(std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>& topk_candidates,
                            dist_t bound, std::vector<float>& hops, int k, int window_size = 5) const{
            if(topk_candidates.size() < k) return false;
            if(hops.size() < window_size) return false;
            // find the median value of the last window size in hops distances
            vector<dist_t> last_window;
            for(int i = hops.size() - window_size; i < hops.size(); i++){
                last_window.push_back(hops[i]);
            }
            sort(last_window.begin(), last_window.end());
            // dist_t median = last_window[window_size / 2];
            dist_t smallest = last_window[0];
            // if the median value is larger than the topk distance, return true
            return (smallest > bound);
            // return (median > bound);

        }

        void get_reachable_in_subgraph(unordered_map<int, vector<int>>& G, int q, unordered_set<int>& V, unordered_set<int>& visited_V) const{
            // we only care the subgraph induced by V
            unordered_set<int>visited;
            visited_V.insert(q);
            queue<int> queue;
            queue.push(q);
            while(!queue.empty() && visited_V.size() < V.size()){
                auto vertex = queue.front();
                queue.pop();
                
                for(auto v: G[vertex]){
                    if(V.count(v) > 0){
                        visited_V.insert(v);
                        if(visited.count(v) == 0){
                            queue.push(v);
                            visited.insert(vertex);
                        }
                    }
                }
            }
        }


        void init_usg(unordered_map<int, unordered_set<int>>& usg, unordered_map<int, vector<int>> &G, unordered_set<int>& vk, vector<int>& gt_list,
                        unordered_map<int,int>& id2index) const{
            for(int i =0; i < vk.size(); ++i){
                unordered_set<int> tmp; // only points in vk will be inserted into tmp
                get_reachable_in_subgraph(G, gt_list[i], vk, tmp);
                for(auto v: tmp){
                    auto index = id2index[v];
                    if(i == index)  continue;
                    usg[i].insert(index);
                }
            }
        }

        void dfs_in_usg(int node, vector<int>& path, unordered_map<int, int>& path_indexes, vector<int>& circle, 
                unordered_set<int>& visited, unordered_map<int, unordered_set<int>>& usg,
                UF_SET & uf)const {
                visited.insert(node);
                path.push_back(node);
                path_indexes[node] = path.size() - 1;
                unordered_set<int> neighbor_set(usg[node]);

                for (int neighbor: neighbor_set) {
                    int neighbor_root = uf.find_set(neighbor);
                    if (neighbor_root != neighbor) {
                        usg[node].erase(neighbor);
                        usg[node].insert(neighbor_root);
                    }

                    if (path_indexes.find(neighbor_root) != path_indexes.end()) {
                        int cycle_start = path_indexes[neighbor_root];
                        int cur_len = path.size() - cycle_start;
                        if (cur_len > circle.size()) {
                            circle = vector<int>(path.begin() + cycle_start, path.end());
                        }
                    }
                    else if (visited.find(neighbor_root) == visited.end()) {
                        dfs_in_usg(neighbor_root, path, path_indexes, circle, visited, usg, uf);
                    }
                }

                path_indexes.erase(node);
                path.pop_back();
            }



        vector<int> find_circle_in_usg(unordered_map<int, unordered_set<int>>& usg,
                UF_SET & uf)const{
            unordered_set<int> visited;
            vector<int> circle;

            for(auto& p: usg){
                int node = p.first;
                if(visited.find(node) == visited.end()){
                    vector<int> path;
                    unordered_map<int, int> path_indexes;
                    dfs_in_usg(node, path, path_indexes, circle, visited, usg, uf);
                }
            }

            return circle;
        }

        // NOTE: the edges pointing to the circle are not updated
        void union_usg(vector<int>& circle, unordered_map<int, unordered_set<int>>& usg,
                UF_SET & uf)const {
                // only update the rscc involved, other rsccs are not affected
                // merge the circle
                int first = circle[0];
                unordered_set<int> out_neighbors(usg[first]);
                for (int i = 1; i < circle.size(); i++) {
                    uf.union_set(circle[i], first);  // who is the root depends on the size
                    out_neighbors.insert(usg[circle[i]].begin(), usg[circle[i]].end());
                }

                unordered_set<int> clean_neighbors;
                int root = uf.find_set(first);
                
                for(auto &neighbor: out_neighbors){
                    auto _ = uf.find_set(neighbor);
                    if(_ != root)
                        clean_neighbors.insert(_);
                }

                for (int i = 0; i < circle.size(); i++) {
                    usg.erase(circle[i]);
                }

                usg[root] = clean_neighbors;
        }

        void get_reachable_in_usg(int root, unordered_map<int, unordered_set<int>>& cur_knn_components,
                                unordered_map<int, unordered_set<int>>& usg, UF_SET & uf, unordered_set<int>& reachable)const {
            std::unordered_set<int> visited;
            reachable.insert(cur_knn_components[root].begin(), cur_knn_components[root].end());
            visited.insert(root);
            std::stack<int> stack;
            stack.push(root);
            while (!stack.empty()) {
                int node = stack.top();
                stack.pop();
                unordered_set<int> neighbors(usg[node]);

                for (int neighbor : neighbors) {
                    int neighbor_root = uf.find_set(neighbor);
                    if (neighbor_root != neighbor) {
                        usg[node].erase(neighbor);
                        usg[node].insert(neighbor_root);
                    }
                    if (visited.count(neighbor_root)) {
                        continue;
                    }
                    visited.insert(neighbor_root);
                    stack.push(neighbor_root);
                    if (cur_knn_components.count(neighbor_root)) {
                        reachable.insert(cur_knn_components[neighbor_root].begin(),
                                        cur_knn_components[neighbor_root].end());
                    }
                }
            }
        }


        int check_finished_recall_prob(unordered_map<int, unordered_set<int>> &cur_knn_components, int recall, int k,
                                        unordered_map<int, unordered_set<int>>& usg,
                                        UF_SET  &uf) const{
            // check whether the recall and prob are satisfied
            // if satisfied, return true
            // else return false
            unordered_map<int, unordered_set<int>> new_knn_components;
            for(auto& p: cur_knn_components){
                auto old_root = p.first;
                auto root = uf.find_set(old_root);
                if(new_knn_components.count(root) > 0){
                    new_knn_components[root].insert(p.second.begin(), p.second.end());
                }else{
                    new_knn_components[root] = unordered_set<int>(p.second.begin(), p.second.end());
                }
            }

            cur_knn_components = new_knn_components;

            int eligible_size = 0;
            for(auto& p: new_knn_components){
                auto root = p.first;
                unordered_set<int> reachable;
                get_reachable_in_usg(root, new_knn_components, usg, uf, reachable);
                if(reachable.size() >= recall){
                    eligible_size += p.second.size();
                }
            }

            return eligible_size;

        }



        vector<int> get_delta0(vector<int>&nodes, int k, unordered_map<int, vector<int>> &G,unordered_map<int, vector<int>> &revG, int recall=43, int prob=40) const{
            boost::unordered_map<int, int> rank_map;
            boost::unordered_map<int, int> parent_map;
            boost::associative_property_map< boost::unordered_map<int, int> > rank_pmap(rank_map);
            boost::associative_property_map< boost::unordered_map<int, int> > parent_pmap(parent_map);
            UF_SET  uf(rank_pmap, parent_pmap);
            unordered_map<int, unordered_set<int>> usg;
            unordered_set<int> vk;

            for(int i = 0; i < k; ++i){
                uf.make_set(i);
                usg[i] = unordered_set<int>();
                vk.insert(nodes[i]);
            }
            unordered_map<int,int> id2index;
            for(int i = 0; i < nodes.size(); ++i){
                id2index[nodes[i]] = i;
            }
            init_usg(usg, G, vk, nodes, id2index);
            while(true){
                auto circle = find_circle_in_usg(usg, uf);
                assert(circle.size() != 1);
                if(circle.size() == 0)  break;
                union_usg(circle, usg, uf);
            }

            unordered_map<int, unordered_set<int>> cur_knn_components;
            for(int i = 0; i < k; ++i){
                auto root = uf.find_set(i);
                if(cur_knn_components.count(root) == 0){
                    cur_knn_components[root] = unordered_set<int>();
                    cur_knn_components[root].insert(i);
                }else{
                    cur_knn_components[root].insert(i);
                }
            }        

        vector<int> ret(9, 0);
        ret[0] = check_finished_recall_prob(cur_knn_components, recall, k, usg, uf);
        if(ret[0] >= k)     return vector<int>(9, k);
        int cur_ret = 1;

        // print_combo3(cur_knn_components, usg, uf, k);

        set<int> Y(vk.begin(), vk.end());
        int i = k;
        for (; i < nodes.size(); i++) {
                int new_point = nodes[i];
                set<int> out_neighbors_raw(G[new_point].begin(), G[new_point].end()), out_neighbors;
                set<int> in_neighbors_raw(revG[new_point].begin(), revG[new_point].end()), in_neighbors;
                set_intersection(out_neighbors_raw.begin(), out_neighbors_raw.end(), Y.begin(), Y.end(),
                                 inserter(out_neighbors, out_neighbors.begin()));
                set_intersection(in_neighbors_raw.begin(), in_neighbors_raw.end(), Y.begin(), Y.end(),
                                 inserter(in_neighbors, in_neighbors.begin()));
                Y.insert(new_point);
                set<int>out_neighbor_roots, in_neighbor_roots;
                for(auto& neighbor: out_neighbors){
                    out_neighbor_roots.insert(uf.find_set(id2index[neighbor]));
                }
                for(auto& neighbor: in_neighbors){
                    in_neighbor_roots.insert(uf.find_set(id2index[neighbor]));
                }
                uf.make_set(i);
                usg[i] = unordered_set<int>(out_neighbor_roots.begin(), out_neighbor_roots.end());

                vector<int>intersect;
                set_intersection(out_neighbor_roots.begin(), out_neighbor_roots.end(), in_neighbor_roots.begin(), in_neighbor_roots.end(), inserter(intersect, intersect.begin()));
                if(intersect.size() > 0){
                    intersect.push_back(i);
                    union_usg(intersect, usg, uf);
                }

                auto i_root = uf.find_set(i);
                for(auto & in_neighbor_root: in_neighbor_roots){
                    auto new_in_nei_root = uf.find_set(in_neighbor_root);
                    if(new_in_nei_root != i_root){
                        assert(usg.count(new_in_nei_root) > 0);
                        usg[new_in_nei_root].insert(i_root);
                    }
                }

                if(i % 100 == 0){
                    while(true){
                        auto circle = find_circle_in_usg(usg, uf);
                        assert(circle.size() != 1);
                        if(circle.size() == 0)  break;
                        union_usg(circle, usg, uf);
                    }

                    // print_combo3(cur_knn_components, usg, uf, i + 1);
                    ret[cur_ret] = check_finished_recall_prob(cur_knn_components, recall, k, usg, uf);
                    if(ret[cur_ret] >= k){
                        // fill the rest as k
                        std::fill_n(ret.begin() + cur_ret, 9 - cur_ret, k);
                        break;
                    }else{
                        if(cur_ret == 8){
                            cerr << "Warning: reach max nodes" << endl;
                            break;
                        }  
                        cur_ret++;
                    }
                }
            }
            return ret;  
        }

        void do_bfs(int k, vector<vector<short>>& subgraph, vector<int>& visited_all, int max_step) const{
            for(int i = 0 ; i < k; i++){
                vector<bool>visited(subgraph.size(), false);
                int start = i, base = i * max_step;
                queue<pair<int,int>>q;
                q.push({start, 0});
                visited[start] = true;
                while(!q.empty()){
                    auto [node, step] = q.front();
                    q.pop();
                    if(step >= max_step)  break;
                    for(auto neighbor : subgraph[node]){
                        if(!visited[neighbor]){
                            visited[neighbor] = true;
                            q.push({neighbor, step + 1});
                            visited_all[base + step]++;
                        }
                    }
                }
            }
        }

        void do_bfs2(int k,
            const vector<vector<short>>& subgraph,
            vector<int>& visited_all,
            int max_step) const
        {
            const int n = (int)subgraph.size();
            vector<int> visited(n, 0);   // 时间戳
            vector<int> q(n);            // BFS 队列缓冲（足够容纳所有节点）
            int epoch = 1;

            for (int i = 0; i < k; ++i) {
                int head = 0, tail = 0;
                q[tail++] = i;                 // 起点就是 i
                visited[i] = epoch;

                const int base = i * max_step;

                for (int step = 0; step < max_step && head < tail; ++step) {
                    const int level_end = tail;               // 当前层区间：[head, level_end)
                    for (int idx = head; idx < level_end; ++idx) {
                        const int u = q[idx];
                        const auto& nbrs = subgraph[u];
                        const int m = (int)nbrs.size();
                        for (int t = 0; t < m; ++t) {
                            const int v = (int)nbrs[t];
                            if (visited[v] != epoch) {
                                visited[v] = epoch;
                                q[tail++] = v;
                            }
                        }
                    }

                    // 统计：这一轮扩展“新发现”的数量（距离 = step+1）
                    visited_all[base + step] = tail - level_end;

                    // 若想统计“前沿大小（距离==step）”，改为：
                    // visited_all[base + step] = level_end - head;

                    head = level_end;
                }

                // 时间戳防溢出
                if (++epoch == std::numeric_limits<int>::max()) {
                    std::fill(visited.begin(), visited.end(), 0);
                    epoch = 1;
                }
            }
        }

        void do_bfs3(int k,
              const vector<vector<short>>& subgraph,
              vector<int>& visited_all) const
        {
            const int n = (int)subgraph.size();
            constexpr int max_step = 4;
            visited_all.assign(k * max_step, 0);

            vector<int> visited(n, 0);
            vector<int> q(n);
            int epoch = 1;

            for (int i = 0; i < k; ++i) {
                int head = 0, tail = 0;
                q[tail++] = i;
                visited[i] = epoch;

                const int base = i * max_step;

                // step 0
                if (head < tail) {
                    const int level_end0 = tail;
                    for (int idx = head; idx < level_end0; ++idx) {
                        const int u = q[idx];
                        const auto& nbrs = subgraph[u];
                        const int m = (int)nbrs.size();
                        for (int t = 0; t < m; ++t) {
                            const int v = (int)nbrs[t];
                            if (visited[v] != epoch) { visited[v] = epoch; q[tail++] = v; }
                        }
                    }
                    visited_all[base + 0] = tail - level_end0;     // 或 level_end0 - head（见上）
                    head = level_end0;
                }

                // step 1
                if (head < tail) {
                    const int level_end1 = tail;
                    for (int idx = head; idx < level_end1; ++idx) {
                        const int u = q[idx];
                        const auto& nbrs = subgraph[u];
                        const int m = (int)nbrs.size();
                        for (int t = 0; t < m; ++t) {
                            const int v = (int)nbrs[t];
                            if (visited[v] != epoch) { visited[v] = epoch; q[tail++] = v; }
                        }
                    }
                    visited_all[base + 1] = tail - level_end1;
                    head = level_end1;
                }

                // step 2
                if (head < tail) {
                    const int level_end2 = tail;
                    for (int idx = head; idx < level_end2; ++idx) {
                        const int u = q[idx];
                        const auto& nbrs = subgraph[u];
                        const int m = (int)nbrs.size();
                        for (int t = 0; t < m; ++t) {
                            const int v = (int)nbrs[t];
                            if (visited[v] != epoch) { visited[v] = epoch; q[tail++] = v; }
                        }
                    }
                    visited_all[base + 2] = tail - level_end2;
                    head = level_end2;
                }

                // step 3
                if (head < tail) {
                    const int level_end3 = tail;
                    for (int idx = head; idx < level_end3; ++idx) {
                        const int u = q[idx];
                        const auto& nbrs = subgraph[u];
                        const int m = (int)nbrs.size();
                        for (int t = 0; t < m; ++t) {
                            const int v = (int)nbrs[t];
                            if (visited[v] != epoch) { visited[v] = epoch; q[tail++] = v; }
                        }
                    }
                    visited_all[base + 3] = tail - level_end3;
                    head = level_end3;
                }

                if (++epoch == std::numeric_limits<int>::max()) {
                    std::fill(visited.begin(), visited.end(), 0);
                    epoch = 1;
                }
            }
        }

        static inline int popcnt64(uint64_t x) {
        #if defined(__GNUC__) || defined(__clang__)
            return __builtin_popcountll(x);
        #else
            // MSVC: return (int)_mm_popcnt_u64(x);
            // 兜底：
            x = x - ((x >> 1) & 0x5555555555555555ULL);
            x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
            return (int)((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
        #endif
        }

        static inline int ctz64_nonzero(uint64_t x) {           // x 必为非 0
        #if defined(__GNUC__) || defined(__clang__)
            return __builtin_ctzll(x);
        #else
            int b = 0; while (((x >> b) & 1ULL) == 0ULL) ++b; return b;
        #endif
        }

        #include <cstdint>
        struct BitGraph {
            int n, W;                    // W = ceil(n/64)
            vector<uint64_t> rows;       // size = n * W, 行主序

            explicit BitGraph(const vector<vector<short>>& g) {
                n = (int)g.size();
                W = (n + 63) >> 6;
                rows.assign((size_t)n * W, 0ULL);
                for (int u = 0; u < n; ++u) {
                    const auto base = (size_t)u * W;
                    for (short sv : g[u]) {
                        int v = (int)sv;
                        rows[base + (v >> 6)] |= 1ULL << (v & 63);
                    }
                }
            }
            BitGraph(int k): n(k), W((k + 63) >> 6), rows((size_t)k * ((k + 63) >> 6), 0ULL) {}
            inline const uint64_t* row(int u) const { return &rows[(size_t)u * W]; }
            inline uint64_t* row(int u) { return &rows[(size_t)u * W]; }
        };


        BitGraph build_subgraph_bitset(const std::vector<int>& nodes)const {
            const int k = (int)nodes.size();

            std::unordered_map<int, uint16_t> id_map;
            id_map.reserve((size_t)(k * 1.3));
            id_map.max_load_factor(0.7f);
            for (int i = 0; i < k; ++i) id_map.emplace(nodes[i], (uint16_t)i);

            BitGraph BG(k);

            for (int i = 0; i < k; ++i) {
                const int v = nodes[i];
                auto* base = (int*)get_linklist0(v);
                const size_t d = getListCount((linklistsizeint*)base);
                const int* p = base + 1, *pe = p + d;

                uint64_t* __restrict row = BG.row(i);
                for (const int* it = p; it < pe; ++it) {
                    auto f = id_map.find(*it);
                    if (f != id_map.end()) {
                        const uint32_t j = f->second;
                        row[j >> 6] |= (1ULL << (j & 63));
                    }
                }
            }
            return BG;
        }

        void do_bfs_bitset_4(const BitGraph& G, int k, vector<int>& visited_all) const{
            const int W = G.W;
            visited_all.resize(k * 4, 0);

            // 小数组在栈上，W<=8
            uint64_t visited[16], frontier[16], accum[16];

            for (int s = 0; s < k; ++s) {
                // init visited = {s}
                for (int w = 0; w < W; ++w) visited[w] = 0ULL;
                visited[s >> 6] |= 1ULL << (s & 63);

                // -------- step 0: frontier = N(s) \ visited
                int cnt = 0;
                {
                    const uint64_t* __restrict rs = G.row(s);
                    for (int w = 0; w < W; ++w) {
                        frontier[w] = rs[w] & ~visited[w];
                        cnt += popcnt64(frontier[w]);
                    }
                    visited_all[s * 4 + 0] = cnt;
                    for (int w = 0; w < W; ++w) visited[w] |= frontier[w];
                }

                // 若空则直接填 0 并继续下一个起点
                bool empty = true; for (int w=0; w<W; ++w) if (frontier[w]) { empty=false; break; }
                if (empty) { visited_all[s*4+1]=visited_all[s*4+2]=visited_all[s*4+3]=0; continue; }

                auto expand_once = [&](int out_idx) {
                    // accum = OR_{u in frontier} row(u)
                    for (int w = 0; w < W; ++w) accum[w] = 0ULL;

                    for (int blk = 0; blk < W; ++blk) {
                        uint64_t f = frontier[blk];
                        while (f) {
                            uint64_t x = f & -f;              // 取最低位 1
        #if defined(__GNUC__) || defined(__clang__)
                            int bit = __builtin_ctzll(f);
        #else
                            // fallback:
                            int bit = 0; while (((f >> bit) & 1ULL) == 0ULL) ++bit;
        #endif
                            int u = (blk << 6) + bit;
                            const uint64_t* __restrict ru = G.row(u);
                            for (int w = 0; w < W; ++w) accum[w] |= ru[w];
                            f ^= x;
                        }
                    }
                    // new frontier = accum \ visited
                    int c = 0;
                    for (int w = 0; w < W; ++w) {
                        frontier[w] = accum[w] & ~visited[w];
                        c += popcnt64(frontier[w]);
                    }
                    visited_all[out_idx] = c;
                    for (int w = 0; w < W; ++w) visited[w] |= frontier[w];

                    // return whether empty
                    for (int w = 0; w < W; ++w) if (frontier[w]) return true;
                    return false;
                };

                // -------- step 1
                if (!expand_once(s*4 + 1)) { visited_all[s*4+2]=visited_all[s*4+3]=0; continue; }
                // -------- step 2
                if (!expand_once(s*4 + 2)) { visited_all[s*4+3]=0; continue; }
                // -------- step 3
                (void)expand_once(s*4 + 3);
            }
        }

        // Generalized BFS with configurable max hop count h. Per-source reachability at each hop step.
        void do_bfs_bitset_h(const BitGraph& G, int k, int h, vector<int>& visited_all) const{
            const int W = G.W;
            visited_all.assign((size_t)k * h, 0);
            if (h <= 0) return;

            vector<uint64_t> visited((size_t)W, 0ULL);
            vector<uint64_t> frontier((size_t)W, 0ULL);
            vector<uint64_t> accum((size_t)W, 0ULL);

            for (int s = 0; s < k; ++s) {
                for (int w = 0; w < W; ++w) visited[w] = 0ULL;
                visited[s >> 6] |= 1ULL << (s & 63);

                // step 0: frontier = N(s) \ visited
                int cnt = 0;
                {
                    const uint64_t* __restrict rs = G.row(s);
                    for (int w = 0; w < W; ++w) {
                        frontier[w] = rs[w] & ~visited[w];
                        cnt += popcnt64(frontier[w]);
                    }
                    visited_all[(size_t)s * h + 0] = cnt;
                    for (int w = 0; w < W; ++w) visited[w] |= frontier[w];
                }

                bool empty = true;
                for (int w = 0; w < W; ++w) if (frontier[w]) { empty = false; break; }
                if (empty) continue;

                for (int step = 1; step < h; ++step) {
                    for (int w = 0; w < W; ++w) accum[w] = 0ULL;
                    for (int blk = 0; blk < W; ++blk) {
                        uint64_t f = frontier[blk];
                        while (f) {
                            uint64_t x = f & -f;
        #if defined(__GNUC__) || defined(__clang__)
                            int bit = __builtin_ctzll(f);
        #else
                            int bit = 0; while (((f >> bit) & 1ULL) == 0ULL) ++bit;
        #endif
                            int u = (blk << 6) + bit;
                            const uint64_t* __restrict ru = G.row(u);
                            for (int w = 0; w < W; ++w) accum[w] |= ru[w];
                            f ^= x;
                        }
                    }
                    int c = 0;
                    for (int w = 0; w < W; ++w) {
                        frontier[w] = accum[w] & ~visited[w];
                        c += popcnt64(frontier[w]);
                    }
                    visited_all[(size_t)s * h + step] = c;
                    for (int w = 0; w < W; ++w) visited[w] |= frontier[w];

                    bool e = true;
                    for (int w = 0; w < W; ++w) if (frontier[w]) { e = false; break; }
                    if (e) break;
                }
            }
        }

        // vector<int>
        void
        induce_subgraph_reachability(vector<int>&nodes, unordered_set<int>& vertices, int k,
                                       vector<int>& visited_all, int max_step=4, long*timing=nullptr) const{
            // auto start = std::chrono::high_resolution_clock::now();
            unordered_map<int,short>id_map;
            for(int i = 0 ; i < nodes.size(); i++){
                id_map[nodes[i]] = i;
            }
            vector<vector<short>> subgraph(nodes.size());
            for(int i = 0 ; i < nodes.size(); i++){
                auto v = nodes[i];
                int *data = (int *) get_linklist0(v);
                size_t size = getListCount((linklistsizeint*)data);
                for(size_t j = 1; j <= size; j++){
                    int candidate_id = *(data + j);
                    if(vertices.find(candidate_id) != vertices.end()){
                        subgraph[i].push_back(id_map[candidate_id]);
                        // revG[candidate_id].push_back(v);
                    }
                }
            }
            // auto end = std::chrono::high_resolution_clock::now();
            // if(timing){
            //     *timing += std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
            // }

            // k = 50;
            // max_step = 4;
            // BitGraph BG(subgraph);

            // vector<int> visited_topk;
            // visited_topk.resize(k * max_step, 0);
            visited_all.clear();
            visited_all.resize(k * max_step, 0);

            // auto start = std::chrono::high_resolution_clock::now();

            do_bfs(k, subgraph, visited_all, max_step);
            // do_bfs2(k, subgraph, visited_topk, max_step);
            // do_bfs3(k, subgraph, visited_all);
            // do_bfs_bitset_4(BG, k, visited_topk);

            // auto end = std::chrono::high_resolution_clock::now();
            // if(timing){
            //     *timing += std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
            // }

            // compare visited_all and visited_topk
            // for(int i = 0 ; i < k * max_step; i++){
            //     if(visited_topk[i] != visited_all[i]){
            //         cerr << "Error: visited_topk > visited_all at index " << i << endl;
            //         assert(false);
            //     }
            // }



            // vector<bool>visited(nodes.size(), false);
            // // unordered_set<int>topk(nodes.begin(), nodes.begin() + k);
            // for(int i = 0 ; i < k; i++){
            //     int start = nodes[i], base = i * max_step;
            //     queue<pair<int,int>>q;
            //     q.push({start, 0});
            //     unordered_set<int>visited;
            //     visited.insert(start);
            //     while(!q.empty()){
            //         auto [node, step] = q.front();
            //         q.pop();
            //         if(step >= max_step)  continue;
            //         for(auto neighbor : subgraph[node]){
            //             if(!visited[neighbor]){
            //                 visited[neighbor] = true;
            //                 q.push({neighbor, step + 1});
            //                 visited_all[base + step]++;
            //                 // if(topk.find(neighbor) != topk.end()){
            //                 //     visited_topk[i * max_step + step]++;
            //                 // }
            //             }
            //         }
            //     }
            // }

            // return get_delta0(nodes, k, subgraph, revG);
        }

        // cut before k nodes are skipped: we at least give a subgraph with k nodes
        void induce_subgraph_norm(vector<int>&nodes, unordered_set<int>& vertices, 
                                std::vector<std::pair<int,int>>& steiner_subgraph,
                                int max_delta0, int k, std::vector<int>&cut) const{
            steiner_subgraph.clear();
            unordered_map<int, int>node_map;
            for(size_t i = 0; i < nodes.size(); i++){
                node_map[nodes[i]] = i;
            }
            for(auto v : vertices){
                int *data = (int *) get_linklist0(v);
                size_t size = getListCount((linklistsizeint*)data);
                for(size_t j = 1; j <= size; j++){
                    int candidate_id = *(data + j);
                    if(vertices.find(candidate_id) != vertices.end()){
                        // steiner_subgraph.emplace_back(v, candidate_id);
                        steiner_subgraph.emplace_back(node_map[v], node_map[candidate_id]);
                    }
                }
            }
            // sort steiner_subgraph by the max of the pair
            sort(steiner_subgraph.begin(), steiner_subgraph.end(), [](const std::pair<int,int>& a, const std::pair<int,int>& b){
                return max(a.first, a.second) < max(b.first, b.second);
            });

            cut.clear();
            cut.resize(max_delta0 + 1 - k, 0);
            int current_cut = k;
            for(int i = 0 ; i < steiner_subgraph.size(); i++){
                auto edge = steiner_subgraph[i];
                if(max(edge.first, edge.second) >= current_cut){
                    while(current_cut <= max(edge.first, edge.second)){
                        cut[current_cut - k] = i;
                        current_cut++;
                    }
                }
            }
            // current_size is current_cut - k
            // max_delta0 + 1 - current_cut is the number of elements to fill

            std::fill_n(cut.begin() + current_cut - k, max_delta0 + 1 - current_cut, steiner_subgraph.size());
        }

        void induce_subgraph(unordered_set<int>& vertices, std::vector<std::pair<int,int>>& steiner_subgraph) const{
            steiner_subgraph.clear();
            for(auto v : vertices){
                int *data = (int *) get_linklist0(v);
                size_t size = getListCount((linklistsizeint*)data);
                for(size_t j = 1; j <= size; j++){
                    int candidate_id = *(data + j);
                    if(vertices.find(candidate_id) != vertices.end()){
                        steiner_subgraph.emplace_back(v, candidate_id);
                    }
                }
            }
        }

        int
        searchBaseLayer4SteinerSubgraph(tableint ep_id, const void *data_point, int k, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;
            int update_threshold = 10;

            // top_candidates - the result set R
            // std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<dist_t, std::vector<dist_t>> topkk_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            topkk_candidates.emplace(dist);
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;


            int cur_window = 0;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if (topk_candidates.size() >= k && -current_node_pair.first > lower_bound) {
                    break;
                }
                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;

                fc->converge_hop_ids.emplace_back(current_node_id);
                fc->converge_hop_distances.emplace_back(-current_node_pair.first);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                if(reach_turning_point(topk_candidates, topkk_candidates.top(), fc->converge_hop_distances, k)){
                    // cerr << "reached turning point, stop search!" << endl;
                    fc->converge_ndc = ndc;
                    unordered_set<int> vertices(fc->converge_hop_ids.begin(), fc->converge_hop_ids.end());
                    while(topk_candidates.size() > 0){
                        auto top = topk_candidates.top();
                        fc->converge_nn_dists.push_back(top.first);
                        fc->converge_nn_ids.push_back(top.second);
                        vertices.insert(top.second);
                        // // insert the 1-hop neighbor
                        // int *tmp_data = (int *) get_linklist0(top.second);
                        // size_t tmp_size = getListCount((linklistsizeint*)tmp_data);
                        // for(size_t j = 1; j <= tmp_size; j++){
                        //     int candidate_id = *(tmp_data + j);
                        //     if(vertices.find(candidate_id) == vertices.end()){
                        //         vertices.insert(candidate_id);
                        //     }
                        // }

                        topk_candidates.pop();
                    }
                    fc->subgraph_size = vertices.size();
                    induce_subgraph(vertices, fc->steiner_subgraph);
                    visited_list_pool_->releaseVisitedList(vl);
                    return 0;
                }

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                // bool update_flag = false;
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                            candidate_set.emplace(-dist, candidate_id);
                            if(topk_candidates.size() < k || dist < topk_candidates.top().first){
                                topk_candidates.emplace(dist, candidate_id);
                                // update_flag = true;
                                if(topk_candidates.size() > k)
                                    topk_candidates.pop();
                                    lower_bound = topk_candidates.top().first;
                                }

                                if(topkk_candidates.size() < update_threshold || dist < topkk_candidates.top()){
                                    topkk_candidates.emplace(dist);
                                    if(topkk_candidates.size() > update_threshold)
                                        topkk_candidates.pop();
                                }
                            }
                    }
                    // if(update_flag) cur_window = 0;
                    // else cur_window++;
                }              

            
            // cerr << " not reaching the turning point!" << endl;
            fc->converge_ndc = ndc;
            unordered_set<int> vertices(fc->converge_hop_ids.begin(), fc->converge_hop_ids.end());
            while(topk_candidates.size() > 0){
                auto top = topk_candidates.top();
                fc->converge_nn_dists.push_back(top.first);
                fc->converge_nn_ids.push_back(top.second);
                vertices.insert(top.second);
                topk_candidates.pop();
            }
            fc->subgraph_size = vertices.size();
            induce_subgraph(vertices, fc->steiner_subgraph);
       
            visited_list_pool_->releaseVisitedList(vl);
            return 1;

        }

        int
        searchBaseLayer4SteinerSubgraphFromCand(tableint ep_id, const void *data_point, int k, int cand, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;
            int update_threshold = 10;

            // top_candidates - the result set R
            // std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<dist_t, std::vector<dist_t>> topkk_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            topkk_candidates.emplace(dist);
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;


            int cur_window = 0;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if (topk_candidates.size() >= k && -current_node_pair.first > lower_bound) {
                    break;
                }
                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;

                fc->converge_hop_ids.emplace_back(current_node_id);
                fc->converge_hop_distances.emplace_back(-current_node_pair.first);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                if(reach_turning_point(topk_candidates, topkk_candidates.top(), fc->converge_hop_distances, k)){
                    // cerr << "reached turning point, stop search!" << endl;
                    fc->converge_ndc = ndc;
                    unordered_set<int> vertices;
                    while(topk_candidates.size() > 0){
                        auto top = topk_candidates.top();
                        fc->converge_nn_dists.push_back(top.first);
                        fc->converge_nn_ids.push_back(top.second);
                        vertices.insert(top.second);
                        // // insert the 1-hop neighbor
                        // int *tmp_data = (int *) get_linklist0(top.second);
                        // size_t tmp_size = getListCount((linklistsizeint*)tmp_data);
                        // for(size_t j = 1; j <= tmp_size; j++){
                        //     int candidate_id = *(tmp_data + j);
                        //     if(vertices.find(candidate_id) == vertices.end()){
                        //         vertices.insert(candidate_id);
                        //     }
                        // }

                        topk_candidates.pop();
                    }
                    auto hop_iter = fc->converge_hop_ids.begin();
                    while(vertices.size() < cand && hop_iter != fc->converge_hop_ids.end()){
                        vertices.insert(*hop_iter);
                        ++hop_iter;
                    }
                    while(vertices.size() < cand && !candidate_set.empty()){
                        int cur_id = candidate_set.top().second;
                        candidate_set.pop();
                        vertices.insert(cur_id);
                    }
                    fc->subgraph_size = vertices.size();
                    induce_subgraph(vertices, fc->steiner_subgraph);
                    visited_list_pool_->releaseVisitedList(vl);
                    return 0;
                }

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                // bool update_flag = false;
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                            candidate_set.emplace(-dist, candidate_id);
                            if(topk_candidates.size() < k || dist < topk_candidates.top().first){
                                topk_candidates.emplace(dist, candidate_id);
                                // update_flag = true;
                                if(topk_candidates.size() > k)
                                    topk_candidates.pop();
                                    lower_bound = topk_candidates.top().first;
                                }

                                if(topkk_candidates.size() < update_threshold || dist < topkk_candidates.top()){
                                    topkk_candidates.emplace(dist);
                                    if(topkk_candidates.size() > update_threshold)
                                        topkk_candidates.pop();
                                }
                            }
                    }
                    if(topk_candidates.size() >= k){
                        fc->converge_hop_bsf_dists.push_back(topk_candidates.top().first);
                    }
                    // if(update_flag) cur_window = 0;
                    // else cur_window++;
                }              

            
            // cerr << " not reaching the turning point!" << endl;
            fc->converge_ndc = ndc;
            unordered_set<int> vertices(fc->converge_hop_ids.begin(), fc->converge_hop_ids.end());
            while(topk_candidates.size() > 0){
                auto top = topk_candidates.top();
                fc->converge_nn_dists.push_back(top.first);
                fc->converge_nn_ids.push_back(top.second);
                vertices.insert(top.second);
                topk_candidates.pop();
            }
            while(vertices.size() < cand && !candidate_set.empty()){
                int cur_id = candidate_set.top().second;
                candidate_set.pop();
                vertices.insert(cur_id);
            }
            fc->subgraph_size = vertices.size();
            induce_subgraph(vertices, fc->steiner_subgraph);
       
            visited_list_pool_->releaseVisitedList(vl);
            return 1;

        }


        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> 
        searchBaseLayerRealAnnie(tableint ep_id, const void *data_point, int k, int update_threshold, int window_size, int prediction, FeatureCollector* fc, int min_ndc = 0) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;
            std::priority_queue<dist_t, std::vector<dist_t>> topkk_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key.
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            topkk_candidates.emplace(dist);
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;
            bool has_predicted = false;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
                candidate_set.pop();
                // Fetch the smallest object in S.
                tableint current_node_id = current_node_pair.second;

                // fc->converge_hop_ids.emplace_back(current_node_id);
                fc->converge_hop_distances.emplace_back(-current_node_pair.first);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                if(!has_predicted && ndc >= min_ndc && reach_turning_point(topk_candidates, topkk_candidates.top(), fc->converge_hop_distances, k, window_size)){
                    has_predicted = true;
                    fc->ndc_until_1NN = ndc;
                    if(ndc >= prediction)
                        break;
                }

                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                        candidate_set.emplace(-dist, candidate_id);
                        if(topk_candidates.size() < k || dist < topk_candidates.top().first){
                            topk_candidates.emplace(dist, candidate_id);
                            // fc->nnset_updates++;
                            // update_flag = true;
                            if(topk_candidates.size() > k){
                                topk_candidates.pop();
                                lower_bound = topk_candidates.top().first;
                           }
                        }
                        if(!has_predicted && (topkk_candidates.size() < update_threshold || dist < topkk_candidates.top())){
                            topkk_candidates.emplace(dist);
                            if(topkk_candidates.size() > update_threshold)
                                topkk_candidates.pop();
                        }
                        if(has_predicted && ndc >= prediction){
                            break;
                        }

                    }
                }
                if(has_predicted && ndc >= prediction){
                    break;
                }
            }
            fc->converge_ndc = ndc;


            visited_list_pool_->releaseVisitedList(vl);
            return topk_candidates;

        }

        #ifndef NO_LIGHTGBM
        // Refining variant of searchBaseLayerRealAnnie. Starts with model 1's prediction as
        // the NDC cap, then re-fires a LightGBM "refiner" at the turning point and every
        // refine_step new NDCs after, replacing the cap with the latest absolute prediction.
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerAnnieRefine(tableint ep_id, const void *data_point,
                                   int k, int update_threshold, int window_size,
                                   AnnieRefineParameters *params, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;
            std::priority_queue<dist_t, std::vector<dist_t>> topkk_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            topkk_candidates.emplace(dist);
            visited_array[ep_id] = visited_array_tag;
            bool has_predicted = false;

            int prediction = params->model1_prediction;
            int ndc_since_refine = 0;
            const float *q = static_cast<const float *>(data_point);

            // Build a feature row in the (static, query, dynamic) order that
            // annie-train-refine.py uses, then call the refiner. Returns the new
            // NDC cap (in the natural qe_label space).
            auto run_refiner = [&]() -> int {
                if ((int)topk_candidates.size() < k) return prediction;  // not enough; keep cap
                double closest, furthest, avg, median, var, p25, p75;
                DARTH_dist_feature_computer(topk_candidates, k, &closest, &furthest, &avg, &median, &var, &p25, &p75);
                double ratio = (furthest > 0) ? (closest / furthest) : 0.0;

                int total_feats = params->static_feat_dim + params->dimensions + 11;
                std::vector<double> feats;
                feats.reserve(total_feats);
                for (int i = 0; i < params->static_feat_dim; ++i) feats.push_back(params->static_feats[i]);
                for (int d = 0; d < params->dimensions; ++d) feats.push_back((double)q[d]);
                feats.push_back((double)ndc);
                feats.push_back((double)params->model1_prediction);
                feats.push_back(closest);
                feats.push_back(furthest);
                feats.push_back(avg);
                feats.push_back(var);
                feats.push_back(median);
                feats.push_back(p25);
                feats.push_back(p75);
                feats.push_back(closest);  // snap_converge_dist (mirrors model 1's column name)
                feats.push_back(ratio);

                double pred_log = params->refine_predictor->predictSingleRow(feats.data(), (int)feats.size());
                double pred_qe = std::exp(pred_log);
                if (pred_qe < (double)ndc) pred_qe = (double)ndc;
                return (int)std::ceil(pred_qe);
            };

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
                candidate_set.pop();
                tableint current_node_id = current_node_pair.second;
                fc->converge_hop_distances.emplace_back(-current_node_pair.first);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                if (!has_predicted &&
                    reach_turning_point(topk_candidates, topkk_candidates.top(), fc->converge_hop_distances, k, window_size)) {
                    has_predicted = true;
                    fc->ndc_until_1NN = ndc;
                    prediction = run_refiner();
                    ndc_since_refine = 0;
                    if (ndc >= prediction) break;
                }

                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;
                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t d = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                        if (has_predicted) ++ndc_since_refine;
                        candidate_set.emplace(-d, candidate_id);
                        if ((int)topk_candidates.size() < k || d < topk_candidates.top().first) {
                            topk_candidates.emplace(d, candidate_id);
                            if ((int)topk_candidates.size() > k) topk_candidates.pop();
                        }
                        if (!has_predicted && ((int)topkk_candidates.size() < update_threshold || d < topkk_candidates.top())) {
                            topkk_candidates.emplace(d);
                            if ((int)topkk_candidates.size() > update_threshold) topkk_candidates.pop();
                        }
                        if (has_predicted && ndc >= prediction) break;
                    }
                }

                if (has_predicted && ndc_since_refine >= params->refine_step && ndc < prediction) {
                    ndc_since_refine = 0;
                    int new_pred = run_refiner();
                    prediction = (new_pred > ndc) ? new_pred : ndc;
                }

                if (has_predicted && ndc >= prediction) break;
            }

            fc->converge_ndc = ndc;
            params->result_ndc = ndc;
            visited_list_pool_->releaseVisitedList(vl);
            return topk_candidates;
        }
        #endif

        vector<int>
        searchBaseLayer4SteinerDelta0PredictionFeat(tableint ep_id, const void *data_point, int k, int update_threshold, int window_size, int max_delta0, FeatureCollector* fc, int min_ndc = 0) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;
            vector<int>topk(k);

            std::priority_queue<dist_t, std::vector<dist_t>> topkk_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key.
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            topkk_candidates.emplace(dist);
            fc->dist_start = dist;
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                // if (topk_candidates.size() >= k && -current_node_pair.first > lower_bound) {
                //     break;
                // }
                candidate_set.pop();
                // Fetch the smallest object in S.
                tableint current_node_id = current_node_pair.second;

                fc->converge_hop_ids.emplace_back(current_node_id);
                fc->converge_hop_distances.emplace_back(-current_node_pair.first);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                if(ndc >= min_ndc && reach_turning_point(topk_candidates, topkk_candidates.top(), fc->converge_hop_distances, k, window_size)){
                    break;
                    // cerr << "reached turning point, stop search!" << endl;
                    // fc->converge_ndc = ndc;
                    // int cnt = 0;
                    // while(topk_candidates.size() > 0){
                    //     auto top = topk_candidates.top();
                    //     fc->converge_nn_dists.push_back(top.first);
                    //     fc->converge_nn_ids.push_back(top.second);
                    //     topk[k - cnt - 1] = top.second;
                    //     cnt++;
                    //     topk_candidates.pop();
                    // }
                    // visited_list_pool_->releaseVisitedList(vl);
                    // return topk;
                }

                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                        candidate_set.emplace(-dist, candidate_id);
                        if(topk_candidates.size() < k || dist < topk_candidates.top().first){
                            topk_candidates.emplace(dist, candidate_id);
                            fc->nnset_updates++;
                            // update_flag = true;
                            if(topk_candidates.size() > k){
                                topk_candidates.pop();
                                lower_bound = topk_candidates.top().first;
                           }
                        }
                        if(topkk_candidates.size() < update_threshold || dist < topkk_candidates.top()){
                            topkk_candidates.emplace(dist);
                            if(topkk_candidates.size() > update_threshold)
                                topkk_candidates.pop();
                        }

                    }
                }
            }              

            
            // cerr << " not reaching the turning point!" << endl;
            vector<std::pair<dist_t, tableint>> all_candidates;
            fc->converge_ndc = ndc;
            fc->converge_hop = fc->converge_hop_ids.size();
            while(topk_candidates.size() > 0){
                auto top = topk_candidates.top();
                fc->converge_nn_dists.push_back(top.first);
                fc->converge_nn_ids.push_back(top.second);
                topk_candidates.pop();
            }

            for(int i = 0; i < fc->converge_hop_ids.size(); ++i){
                all_candidates.emplace_back(fc->converge_hop_distances[i], fc->converge_hop_ids[i]);
            }

            auto start = std::chrono::high_resolution_clock::now();
            fc->candidates.clear();
            fc->candidates_dists.clear();
            int num_popped = fc->converge_hop_ids.size(), candidate_size = candidate_set.size();
            
            
            while(all_candidates.size() < max_delta0 + num_popped && !candidate_set.empty()){
                all_candidates.emplace_back(-candidate_set.top().first, candidate_set.top().second);
                candidate_set.pop();
            }

            // sort by distance
            sort(all_candidates.begin(), all_candidates.end());
            if(all_candidates.size() > max_delta0)
                all_candidates.resize(max_delta0);

            for(auto p : all_candidates){
                fc->candidates.push_back(p.second);
                fc->candidates_dists.push_back(p.first);
            }

            // int cnt = fc->candidates.size();
            // // auto bound = all_candidates[min(num_popped + int(candidate_size*0.5), candidate_size)].first;
            // for(int i = 0; i < all_candidates.size(); ++i){
            //     if(cnt >= max_delta0) break;
            //     auto cand = all_candidates[i];
            //     int *data = (int *) get_linklist0(cand.second);
            //     size_t size = getListCount((linklistsizeint*)data);
            //     for (size_t j = 1; j <= size; j++) {
            //         int candidate_id = *(data + j);
            //         if(visited_array[candidate_id] == visited_array_tag) continue;
            //         visited_array[candidate_id] = visited_array_tag;
            //         char *currObj1 = (getDataByInternalId(candidate_id));    
            //         // dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
            //         // if(dist <= bound){
            //             fc->candidates.push_back(candidate_id);
            //             fc->candidates_dists.push_back(dist);
            //             ++cnt;
            //         // }
            //         if(cnt >= max_delta0) break;
            //     }
            // }

        
            //fc->eligible_size = 
            // induce_subgraph_reachability(fc->candidates, vertices, k, fc->visited_topk, 4, &fc->feat_time2);


            auto bg = build_subgraph_bitset(fc->candidates);
            // // auto end1 = std::chrono::high_resolution_clock::now();
            // // fc->feat_time2 = std::chrono::duration_cast<std::chrono::microseconds>(end1 - start).count();
            do_bfs_bitset_4(bg, k, fc->visited_all);

            auto end = std::chrono::high_resolution_clock::now();
            fc->feat_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

            // confirm visited_all and visited_topk are the same
            // for(int i = 0 ; i < k * 4; i++){
            //     if(fc->visited_all[i] != fc->visited_topk[i]){
            //         cerr << "Error: visited_all < visited_topk at index " << i << ", visited_all: " << fc->visited_all[i] << ", visited_topk: " << fc->visited_topk[i] << endl;
            //         assert(false);
            //     }
            // }

            vector<int>topk_ids(k, 0);
            for(int i = 0 ; i < topk_ids.size(); ++i){
                topk_ids[i] = all_candidates[i].second;
            }

            // reverse converge_nn_ids
            // reverse(fc->converge_nn_ids.begin(), fc->converge_nn_ids.end());
            // cerr << "fc->converge_nn_ids:" <<endl;
            // for(const auto& id : fc->converge_nn_ids){
            //     cerr << id << " ";
            // }
            // cerr << endl;
            // cerr << "topk_ids:" <<endl;
            // for(const auto& id : topk_ids){
            //     cerr << id << " ";
            // }
            // cerr << endl;
            // // check whether they are the same set
            // unordered_set<int> converge_set(fc->converge_nn_ids.begin(), fc->converge_nn_ids.end());
            // unordered_set<int> topk_set(topk_ids.begin(), topk_ids.end());
            // if(converge_set != topk_set){
            //     cerr << "Error: converge_set and topk_set are different!" << endl;
            // }

            visited_list_pool_->releaseVisitedList(vl);
            return topk_ids;

        }

        // h-sensitivity variant: same as searchBaseLayer4SteinerDelta0PredictionFeat but BFS depth h is configurable.
        vector<int>
        searchBaseLayer4SteinerDelta0PredictionFeatH(tableint ep_id, const void *data_point, int k, int update_threshold, int window_size, int max_delta0, int hop_count, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;

            std::priority_queue<dist_t, std::vector<dist_t>> topkk_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            topkk_candidates.emplace(dist);
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
                candidate_set.pop();
                tableint current_node_id = current_node_pair.second;

                fc->converge_hop_ids.emplace_back(current_node_id);
                fc->converge_hop_distances.emplace_back(-current_node_pair.first);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                if(reach_turning_point(topk_candidates, topkk_candidates.top(), fc->converge_hop_distances, k, window_size)){
                    break;
                }

                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                        candidate_set.emplace(-dist, candidate_id);
                        if(topk_candidates.size() < k || dist < topk_candidates.top().first){
                            topk_candidates.emplace(dist, candidate_id);
                            fc->nnset_updates++;
                            if(topk_candidates.size() > k){
                                topk_candidates.pop();
                                lower_bound = topk_candidates.top().first;
                           }
                        }
                        if(topkk_candidates.size() < update_threshold || dist < topkk_candidates.top()){
                            topkk_candidates.emplace(dist);
                            if(topkk_candidates.size() > update_threshold)
                                topkk_candidates.pop();
                        }
                    }
                }
            }

            vector<std::pair<dist_t, tableint>> all_candidates;
            fc->converge_ndc = ndc;
            fc->converge_hop = fc->converge_hop_ids.size();
            while(topk_candidates.size() > 0){
                auto top = topk_candidates.top();
                fc->converge_nn_dists.push_back(top.first);
                fc->converge_nn_ids.push_back(top.second);
                topk_candidates.pop();
            }

            for(int i = 0; i < fc->converge_hop_ids.size(); ++i){
                all_candidates.emplace_back(fc->converge_hop_distances[i], fc->converge_hop_ids[i]);
            }

            auto start = std::chrono::high_resolution_clock::now();
            fc->candidates.clear();
            fc->candidates_dists.clear();
            int num_popped = fc->converge_hop_ids.size();

            while(all_candidates.size() < max_delta0 + num_popped && !candidate_set.empty()){
                all_candidates.emplace_back(-candidate_set.top().first, candidate_set.top().second);
                candidate_set.pop();
            }

            sort(all_candidates.begin(), all_candidates.end());
            if(all_candidates.size() > max_delta0)
                all_candidates.resize(max_delta0);

            for(auto p : all_candidates){
                fc->candidates.push_back(p.second);
                fc->candidates_dists.push_back(p.first);
            }

            auto bg = build_subgraph_bitset(fc->candidates);
            do_bfs_bitset_h(bg, k, hop_count, fc->visited_all);

            auto end = std::chrono::high_resolution_clock::now();
            fc->feat_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

            vector<int>topk_ids(k, 0);
            for(int i = 0 ; i < (int)topk_ids.size(); ++i){
                topk_ids[i] = all_candidates[i].second;
            }

            visited_list_pool_->releaseVisitedList(vl);
            return topk_ids;
        }

        vector<int>
        searchKnnPlain4SteinerDelta0PredictionFeatH(const void *query_data, int k, int update_k, int window_size, int max_delta0, int hop_count, FeatureCollector* fc) const {
            unsigned entry_point = enterpoint_node_;
            tableint currObj = entry_point;
            return searchBaseLayer4SteinerDelta0PredictionFeatH(currObj, query_data, k, update_k, window_size, max_delta0, hop_count, fc);
        }

        // int
        // searchBaseLayer4PredictionMomentNDC(tableint ep_id, const void *data_point, int k, int update_threshold, int window_size) const {
        //     VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        //     vl_type *visited_array = vl->mass;
        //     vl_type visited_array_tag = vl->curV;
        //     int ndc = 1;
        //     vector<int>topk(k);

        //     std::priority_queue<dist_t, std::vector<dist_t>> topkk_candidates;
        //     std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
        //     std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;
        //     dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

        //     candidate_set.emplace(-dist, ep_id);
        //     topk_candidates.emplace(dist, ep_id);
        //     topkk_candidates.emplace(dist);
        //     dist_t lower_bound = dist + 1;
        //     visited_array[ep_id] = visited_array_tag;

        //     while (!candidate_set.empty()) {
        //         std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
        //         candidate_set.pop();
        //         tableint current_node_id = current_node_pair.second;
        //         int *data = (int *) get_linklist0(current_node_id);
        //         size_t size = getListCount((linklistsizeint*)data);

        //         if(reach_turning_point(topk_candidates, topkk_candidates.top(), fc->converge_hop_distances, k, window_size)){
        //             break;
        //         }

        //         for (size_t j = 1; j <= size; j++) {
        //             int candidate_id = *(data + j);
        //             if (!(visited_array[candidate_id] == visited_array_tag)) {
        //                 visited_array[candidate_id] = visited_array_tag;

        //                 char *currObj1 = (getDataByInternalId(candidate_id));
        //                 dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
        //                 ++ndc;
        //                 candidate_set.emplace(-dist, candidate_id);
        //                 if(topk_candidates.size() < k || dist < topk_candidates.top().first){
        //                     topk_candidates.emplace(dist, candidate_id);
        //                     fc->nnset_updates++;
        //                     // update_flag = true;
        //                     if(topk_candidates.size() > k){
        //                         topk_candidates.pop();
        //                         lower_bound = topk_candidates.top().first;
        //                    }
        //                 }
        //                 if(topkk_candidates.size() < update_threshold || dist < topkk_candidates.top()){
        //                     topkk_candidates.emplace(dist);
        //                     if(topkk_candidates.size() > update_threshold)
        //                         topkk_candidates.pop();
        //                 }
        //             }
        //         }
        //     }  
        //     return ndc;            
        // }


        vector<int>
        searchBaseLayer4SteinerDelta0PredictionFeatGamma(tableint ep_id, const void *data_point, int k, float gamma, int max_delta0, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;

            // top_candidates - the result set R
            // std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            fc->dist_start = dist;
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if (topk_candidates.size() >= k && -current_node_pair.first > lower_bound * (1+gamma)) {
                    break;
                }
                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;

                fc->converge_hop_ids.emplace_back(current_node_id);
                fc->converge_hop_distances.emplace_back(-current_node_pair.first);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                // bool update_flag = false;
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                        candidate_set.emplace(-dist, candidate_id);
                        if(topk_candidates.size() < k || dist < topk_candidates.top().first){
                            topk_candidates.emplace(dist, candidate_id);
                            fc->nnset_updates++;
                            // update_flag = true;
                            if(topk_candidates.size() > k){
                                topk_candidates.pop();
                                lower_bound = topk_candidates.top().first;
                            }
                        }
                    }
                }
            }              
            
            // cerr << " not reaching the turning point!" << endl;
            // lower_bound = topk_candidates.top().first * (1 + 0.15);
            // timing
            vector<std::pair<dist_t, tableint>> all_candidates;
            fc->converge_ndc = ndc;
            fc->converge_hop = fc->converge_hop_ids.size();
            while(topk_candidates.size() > 0){
                auto top = topk_candidates.top();
                fc->converge_nn_dists.push_back(top.first);
                fc->converge_nn_ids.push_back(top.second);
                topk_candidates.pop();
            }

            for(int i = 0; i < fc->converge_hop_ids.size(); ++i){
                all_candidates.emplace_back(fc->converge_hop_distances[i], fc->converge_hop_ids[i]);
            }

            // auto start = std::chrono::high_resolution_clock::now();
            fc->candidates.clear();
            fc->candidates_dists.clear();
            int num_popped = fc->converge_hop_ids.size(), candidate_size = candidate_set.size();
            
            
            while(all_candidates.size() < max_delta0 + num_popped && !candidate_set.empty()){
                all_candidates.emplace_back(-candidate_set.top().first, candidate_set.top().second);
                candidate_set.pop();
            }

            // sort by distance
            sort(all_candidates.begin(), all_candidates.end());
            if(all_candidates.size() > max_delta0)
                all_candidates.resize(max_delta0);

            unordered_set<int> vertices;
            for(auto p : all_candidates){
                // if(p.first > lower_bound)  break;
                vertices.insert(p.second);
                fc->candidates.push_back(p.second);
                fc->candidates_dists.push_back(p.first);
            }

        
            //fc->eligible_size = 
            // induce_subgraph_reachability(fc->candidates, vertices, k, fc->visited_topk, 4, &fc->feat_time2);


            auto bg = build_subgraph_bitset(fc->candidates);
            // // auto end1 = std::chrono::high_resolution_clock::now();
            // // fc->feat_time2 = std::chrono::duration_cast<std::chrono::microseconds>(end1 - start).count();
            do_bfs_bitset_4(bg, k, fc->visited_all);

            // auto end = std::chrono::high_resolution_clock::now();
            // fc->feat_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

            // confirm visited_all and visited_topk are the same
            // for(int i = 0 ; i < k * 4; i++){
            //     if(fc->visited_all[i] != fc->visited_topk[i]){
            //         cerr << "Error: visited_all < visited_topk at index " << i << ", visited_all: " << fc->visited_all[i] << ", visited_topk: " << fc->visited_topk[i] << endl;
            //         assert(false);
            //     }
            // }

            vector<int>topk_ids(k, 0);
            for(int i = 0 ; i < topk_ids.size(); ++i){
                topk_ids[i] = all_candidates[i].second;
            }
            visited_list_pool_->releaseVisitedList(vl);
            return topk_ids;
        }

        vector<int>
        searchBaseLayer4SteinerDelta0PredictionFeatEf(tableint ep_id, const void *data_point, int k, int ef, int max_delta0, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1, nstep = 0;

            // top_candidates - the result set R
            // std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            fc->dist_start = dist;
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;

                fc->converge_hop_ids.emplace_back(current_node_id);
                fc->converge_hop_distances.emplace_back(-current_node_pair.first);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                // bool update_flag = false;
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                        candidate_set.emplace(-dist, candidate_id);
                        if(topk_candidates.size() < k || dist < topk_candidates.top().first){
                            topk_candidates.emplace(dist, candidate_id);
                            fc->nnset_updates++;
                            // update_flag = true;
                            if(topk_candidates.size() > k){
                                topk_candidates.pop();
                                lower_bound = topk_candidates.top().first;
                            }
                        }
                    }
                }
                ++nstep;
                if(nstep >= ef) break;
            }              
            
            // cerr << " not reaching the turning point!" << endl;
            // lower_bound = topk_candidates.top().first * (1 + 0.15);
            // timing
            vector<std::pair<dist_t, tableint>> all_candidates;
            fc->converge_ndc = ndc;
            fc->converge_hop = fc->converge_hop_ids.size();
            while(topk_candidates.size() > 0){
                auto top = topk_candidates.top();
                fc->converge_nn_dists.push_back(top.first);
                fc->converge_nn_ids.push_back(top.second);
                topk_candidates.pop();
            }

            for(int i = 0; i < fc->converge_hop_ids.size(); ++i){
                all_candidates.emplace_back(fc->converge_hop_distances[i], fc->converge_hop_ids[i]);
            }

            // auto start = std::chrono::high_resolution_clock::now();
            fc->candidates.clear();
            fc->candidates_dists.clear();
            int num_popped = fc->converge_hop_ids.size(), candidate_size = candidate_set.size();
            
            
            while(all_candidates.size() < max_delta0 + num_popped && !candidate_set.empty()){
                all_candidates.emplace_back(-candidate_set.top().first, candidate_set.top().second);
                candidate_set.pop();
            }

            // sort by distance
            sort(all_candidates.begin(), all_candidates.end());
            if(all_candidates.size() > max_delta0)
                all_candidates.resize(max_delta0);

            unordered_set<int> vertices;
            for(auto p : all_candidates){
                // if(p.first > lower_bound)  break;
                vertices.insert(p.second);
                fc->candidates.push_back(p.second);
                fc->candidates_dists.push_back(p.first);
            }

        
            //fc->eligible_size = 
            // induce_subgraph_reachability(fc->candidates, vertices, k, fc->visited_topk, 4, &fc->feat_time2);


            auto bg = build_subgraph_bitset(fc->candidates);
            // // auto end1 = std::chrono::high_resolution_clock::now();
            // // fc->feat_time2 = std::chrono::duration_cast<std::chrono::microseconds>(end1 - start).count();
            do_bfs_bitset_4(bg, k, fc->visited_all);

            // auto end = std::chrono::high_resolution_clock::now();
            // fc->feat_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

            // confirm visited_all and visited_topk are the same
            // for(int i = 0 ; i < k * 4; i++){
            //     if(fc->visited_all[i] != fc->visited_topk[i]){
            //         cerr << "Error: visited_all < visited_topk at index " << i << ", visited_all: " << fc->visited_all[i] << ", visited_topk: " << fc->visited_topk[i] << endl;
            //         assert(false);
            //     }
            // }

            vector<int>topk_ids(k, 0);
            for(int i = 0 ; i < topk_ids.size(); ++i){
                topk_ids[i] = all_candidates[i].second;
            }
            visited_list_pool_->releaseVisitedList(vl);
            return topk_ids;
        }


        vector<int>
        searchBaseLayer4SteinerDelta0PredictionFeatNDCUB(tableint ep_id, const void *data_point, int k, int ndc_ub, int max_delta0, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;

            // top_candidates - the result set R
            // std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            fc->dist_start = dist;
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;

                fc->converge_hop_ids.emplace_back(current_node_id);
                fc->converge_hop_distances.emplace_back(-current_node_pair.first);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                // bool update_flag = false;
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                        candidate_set.emplace(-dist, candidate_id);
                        if(topk_candidates.size() < k || dist < topk_candidates.top().first){
                            topk_candidates.emplace(dist, candidate_id);
                            fc->nnset_updates++;
                            // update_flag = true;
                            if(topk_candidates.size() > k){
                                topk_candidates.pop();
                                lower_bound = topk_candidates.top().first;
                            }
                        }
                        if(ndc >= ndc_ub)   break;
                    }
                }
                if(ndc >= ndc_ub)   break;
                    // if(update_flag) cur_window = 0;
                    // else cur_window++;
            }              
            
            // cerr << " not reaching the turning point!" << endl;
            // lower_bound = topk_candidates.top().first * (1 + 0.15);
            // timing
            vector<std::pair<dist_t, tableint>> all_candidates;
            fc->converge_ndc = ndc;
            fc->converge_hop = fc->converge_hop_ids.size();
            while(topk_candidates.size() > 0){
                auto top = topk_candidates.top();
                fc->converge_nn_dists.push_back(top.first);
                fc->converge_nn_ids.push_back(top.second);
                topk_candidates.pop();
            }

            for(int i = 0; i < fc->converge_hop_ids.size(); ++i){
                all_candidates.emplace_back(fc->converge_hop_distances[i], fc->converge_hop_ids[i]);
            }

            // auto start = std::chrono::high_resolution_clock::now();
            fc->candidates.clear();
            fc->candidates_dists.clear();
            int num_popped = fc->converge_hop_ids.size(), candidate_size = candidate_set.size();
            
            
            while(all_candidates.size() < max_delta0 + num_popped && !candidate_set.empty()){
                all_candidates.emplace_back(-candidate_set.top().first, candidate_set.top().second);
                candidate_set.pop();
            }

            // sort by distance
            sort(all_candidates.begin(), all_candidates.end());
            if(all_candidates.size() > max_delta0)
                all_candidates.resize(max_delta0);

            unordered_set<int> vertices;
            for(auto p : all_candidates){
                // if(p.first > lower_bound)  break;
                vertices.insert(p.second);
                fc->candidates.push_back(p.second);
                fc->candidates_dists.push_back(p.first);
            }

        
            //fc->eligible_size = 
            // induce_subgraph_reachability(fc->candidates, vertices, k, fc->visited_topk, 4, &fc->feat_time2);


            auto bg = build_subgraph_bitset(fc->candidates);
            // // auto end1 = std::chrono::high_resolution_clock::now();
            // // fc->feat_time2 = std::chrono::duration_cast<std::chrono::microseconds>(end1 - start).count();
            do_bfs_bitset_4(bg, k, fc->visited_all);

            // auto end = std::chrono::high_resolution_clock::now();
            // fc->feat_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

            // confirm visited_all and visited_topk are the same
            // for(int i = 0 ; i < k * 4; i++){
            //     if(fc->visited_all[i] != fc->visited_topk[i]){
            //         cerr << "Error: visited_all < visited_topk at index " << i << ", visited_all: " << fc->visited_all[i] << ", visited_topk: " << fc->visited_topk[i] << endl;
            //         assert(false);
            //     }
            // }

            vector<int>topk_ids(k, 0);
            for(int i = 0 ; i < topk_ids.size(); ++i){
                topk_ids[i] = all_candidates[i].second;
            }
            visited_list_pool_->releaseVisitedList(vl);
            return topk_ids;
        }


        int 
        searchBaseLayer4FindGamma(tableint ep_id, const void *data_point, int k, float gamma) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if (topk_candidates.size() >= k && -current_node_pair.first > lower_bound * (1+gamma)) {
                    break;
                }
                candidate_set.pop();
                tableint current_node_id = current_node_pair.second;

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                        candidate_set.emplace(-dist, candidate_id);
                        if(topk_candidates.size() < k || dist < topk_candidates.top().first){
                            topk_candidates.emplace(dist, candidate_id);
                            if(topk_candidates.size() > k){
                                topk_candidates.pop();
                                lower_bound = topk_candidates.top().first;
                            }
                        }
                    }
                }
            } 
            visited_list_pool_->releaseVisitedList(vl);             
            return ndc;
        }

        void
        searchBaseLayer4LAETFeatGamma(tableint ep_id, const void *data_point, int k, float gamma, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1, nhop = 0;

            // top_candidates - the result set R
            // std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            fc->dist_start = dist;
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if (topk_candidates.size() >= k && -current_node_pair.first > lower_bound * (1+gamma)) {
                    break;
                }
                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);
                ++nhop;

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                // bool update_flag = false;
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                        candidate_set.emplace(-dist, candidate_id);
                        if(topk_candidates.size() < k || dist < topk_candidates.top().first){
                            topk_candidates.emplace(dist, candidate_id);
                            fc->nnset_updates++;
                            // update_flag = true;
                            if(topk_candidates.size() > k)
                                topk_candidates.pop();
                                lower_bound = topk_candidates.top().first;
                            }
                        }
                    }
                    // if(update_flag) cur_window = 0;
                    // else cur_window++;
                }              
            
            fc->converge_ndc = ndc;
            fc->converge_hop = nhop;
            while(topk_candidates.size() > 0){
                auto top = topk_candidates.top();
                fc->converge_nn_dists.push_back(top.first);
                topk_candidates.pop();
            }
            visited_list_pool_->releaseVisitedList(vl);
        }

        void
        searchBaseLayer4LAETFeatNDC(tableint ep_id, const void *data_point, int k, int ndc_ub, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1, nhop = 0;

            // top_candidates - the result set R
            // std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            fc->dist_start = dist;
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if (topk_candidates.size() >= k && -current_node_pair.first > lower_bound) {
                    break;
                }
                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);
                ++nhop;

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                // bool update_flag = false;
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                        candidate_set.emplace(-dist, candidate_id);
                        if(topk_candidates.size() < k || dist < topk_candidates.top().first){
                            topk_candidates.emplace(dist, candidate_id);
                            fc->nnset_updates++;
                            // update_flag = true;
                            if(topk_candidates.size() > k)
                                topk_candidates.pop();
                                lower_bound = topk_candidates.top().first;
                            }
                        }
                        if(ndc >= ndc_ub) break;
                    }
                    if(ndc >= ndc_ub) break;
                }              
            
            fc->converge_ndc = ndc;
            fc->converge_hop = nhop;
            while(topk_candidates.size() > 0){
                auto top = topk_candidates.top();
                fc->converge_nn_dists.push_back(top.first);
                topk_candidates.pop();
            }
            visited_list_pool_->releaseVisitedList(vl);
        }


        int
        searchBaseLayer4CandListAndMaxSubgraph(tableint ep_id, const void *data_point, int k, int bound_len, int window_size, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            k = 500;
            int ndc = 1;
            int update_threshold = bound_len;
            int max_delta0 = 1000;

            // top_candidates - the result set R
            // std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<dist_t, std::vector<dist_t>> topkk_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            topkk_candidates.emplace(dist);
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;


            int cur_window = 0;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if (topk_candidates.size() >= k && -current_node_pair.first > lower_bound) {
                    break;
                }
                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;

                fc->converge_hop_ids.emplace_back(current_node_id);
                fc->converge_hop_distances.emplace_back(-current_node_pair.first);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                if(reach_turning_point(topk_candidates, topkk_candidates.top(), fc->converge_hop_distances, k, window_size)){
                    fc->converge_ndc = ndc;
                    unordered_set<int> vertices;
                    fc->candidates.clear();
                    fc->candidates_dists.clear();
                    while(topk_candidates.size() > 0){
                        auto top = topk_candidates.top();
                        vertices.insert(top.second);
                        fc->candidates.push_back(top.second);
                        fc->candidates_dists.push_back(top.first);
                        topk_candidates.pop();
                    }
                    int i = 0;
                    while(vertices.size() < max_delta0 && i < fc->converge_hop_ids.size()){
                        int cand = fc->converge_hop_ids[i];
                        float cand_dist = fc->converge_hop_distances[i];
                        if(vertices.find(cand) == vertices.end()){
                            vertices.insert(cand);
                            fc->candidates.push_back(cand);
                            fc->candidates_dists.push_back(cand_dist);                            
                        }
                        ++i;
                    }
                    while(vertices.size() < max_delta0 && !candidate_set.empty()){
                        int cur_id = candidate_set.top().second;
                        auto cur_dist = -candidate_set.top().first;
                        if(vertices.find(cur_id) == vertices.end()){
                            vertices.insert(cur_id);
                            fc->candidates.push_back(cur_id);
                            fc->candidates_dists.push_back(cur_dist);
                        }
                        candidate_set.pop();
                    }
                    induce_subgraph_norm(fc->candidates, vertices, fc->steiner_subgraph, max_delta0, 50, fc->cut);
                    visited_list_pool_->releaseVisitedList(vl);
                    return 0;
                }

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                // bool update_flag = false;
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                        candidate_set.emplace(-dist, candidate_id);
                        if(topk_candidates.size() < k || dist < topk_candidates.top().first){
                            topk_candidates.emplace(dist, candidate_id);
                            // update_flag = true;
                            if(topk_candidates.size() > k)
                                topk_candidates.pop();
                                lower_bound = topk_candidates.top().first;
                            }

                            if(topkk_candidates.size() < update_threshold || dist < topkk_candidates.top()){
                                topkk_candidates.emplace(dist);
                                if(topkk_candidates.size() > update_threshold)
                                    topkk_candidates.pop();
                            }
                    }
                }
                    if(topk_candidates.size() >= k){
                        fc->converge_hop_bsf_dists.push_back(topk_candidates.top().first);
                    }
                    // if(update_flag) cur_window = 0;
                    // else cur_window++;
                }              

            fc->converge_ndc = ndc;
            unordered_set<int> vertices;
            fc->candidates.clear();
            while(topk_candidates.size() > 0){
                auto top = topk_candidates.top();
                vertices.insert(top.second);
                fc->candidates.push_back(top.second);
                fc->candidates_dists.push_back(top.first);
                topk_candidates.pop();
            }
            int i = 0;
            while(vertices.size() < max_delta0 && i < fc->converge_hop_ids.size()){
                auto cand = fc->converge_hop_ids[i];
                auto cand_dist = fc->converge_hop_distances[i];
                if(vertices.find(cand) == vertices.end()){
                    vertices.insert(cand);
                    fc->candidates.push_back(cand_dist);
                }
                ++i;
            }
            while(vertices.size() < max_delta0 && !candidate_set.empty()){
                int cur_id = candidate_set.top().second;
                auto cur_dist = -candidate_set.top().first;
                if(vertices.find(cur_id) == vertices.end()){
                    vertices.insert(cur_id);
                    fc->candidates.push_back(cur_id);
                    fc->candidates_dists.push_back(cur_dist);
                }
                candidate_set.pop();
            }
            induce_subgraph_norm(fc->candidates, vertices, fc->steiner_subgraph, max_delta0, k, fc->cut);
            visited_list_pool_->releaseVisitedList(vl);
            return 1;
        }

        vector<int>
        searchBaseLayer4CandListAndMaxSubgraphSmallEf(tableint ep_id, const void *data_point, int ef, bool full, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;
            int max_delta0=1000;
            int k = 50;

            // top_candidates - the result set R
            vector<pair<dist_t, tableint>> all_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;

            // for(int i = 0; i < 5 ; ++i){
            //     char * query = getDataByInternalId(i);
            //     int* data = (int *) get_linklist0(i);
            //     size_t size = getListCount((linklistsizeint*)data);
            //     for(size_t j = 1; j <= size; j++){
            //         int candidate_id = *(data + j);
            //         char *currObj1 = (getDataByInternalId(candidate_id));
            //         dist_t dist = fstdistfunc_(query, currObj1, dist_func_param_);
            //         cerr << dist << ",";
            //     }
            //     cerr << endl;
            // }

            // vector<int>rand_points(50);
            // for(int i = 0 ; i < rand_points.size(); ++i){
            //     rand_points[i] = rand() % cur_element_count;
            // }
            // for(auto rp : rand_points){
            //     if(!(visited_array[rp] == visited_array_tag)){
            //         visited_array[rp] = visited_array_tag;
            //         char *currObj1 = (getDataByInternalId(rp));
            //         dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
            //         ++ndc;
            //         candidate_set.emplace(-dist, rp);
            //         if(topk_candidates.size() < ef || dist < topk_candidates.top().first){
            //             topk_candidates.emplace(dist, rp);
            //             if(topk_candidates.size() > ef){
            //                 topk_candidates.pop();
            //                 lower_bound = topk_candidates.top().first;
            //             }

            //         }
            //     }
            // }


            int cur_window = 0;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if (topk_candidates.size() >= k && -current_node_pair.first > lower_bound) {
                    break;
                }
                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;

                all_candidates.emplace_back(-current_node_pair.first, current_node_id);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                // bool update_flag = false;
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                        candidate_set.emplace(-dist, candidate_id);
                            if(topk_candidates.size() < ef || dist < topk_candidates.top().first){
                                
                                topk_candidates.emplace(dist, candidate_id);
                                // update_flag = true;
                                if(topk_candidates.size() > ef){
                                    topk_candidates.pop();
                                    lower_bound = topk_candidates.top().first;
                                }

                            }
                    }
                }    
            }          

            fc->converge_ndc = ndc;
            fc->candidates.clear();
            fc->candidates_dists.clear();
            int num_popped = all_candidates.size(), candidate_size = candidate_set.size();
            sort(all_candidates.begin(), all_candidates.end());
            
            while(all_candidates.size() < max_delta0 + num_popped && !candidate_set.empty()){
                all_candidates.emplace_back(-candidate_set.top().first, candidate_set.top().second);
                candidate_set.pop();
            }
            // vector<pair<dist_t, tableint>> remaining_candidates;
            // while(!candidate_set.empty() && remaining_candidates.size() < max_delta0){
            //     remaining_candidates.emplace_back(-candidate_set.top().first, candidate_set.top().second);
            //     candidate_set.pop();
            // }
            // sort(remaining_candidates.begin(), remaining_candidates.end());
            // // merge two list
            // int i = 0, j = 0;
            // vector<pair<dist_t, tableint>>result_candidates;
            // while(result_candidates.size() < max_delta0 && (i < all_candidates.size() || j < remaining_candidates.size())){
            //     if(i < all_candidates.size() && (j >= remaining_candidates.size() || all_candidates[i].first <= remaining_candidates[j].first)){
            //         result_candidates.emplace_back(all_candidates[i]);
            //         i++;
            //     } else if(j < remaining_candidates.size()){
            //         result_candidates.emplace_back(remaining_candidates[j]);
            //         j++;
            //     }
            // }

            // all_candidates = result_candidates;

            // sort by distance
            sort(all_candidates.begin(), all_candidates.end());
            if(all_candidates.size() > max_delta0)
                all_candidates.resize(max_delta0);

            unordered_set<int> vertices;
            for(auto p : all_candidates){
                vertices.insert(p.second);
                fc->candidates.push_back(p.second);
                fc->candidates_dists.push_back(p.first);
            }

            if(full && all_candidates.size() < max_delta0){
                auto bound = all_candidates[min(num_popped + int(candidate_size*0.5), candidate_size)].first;
                // add the 1-hop neighbors of the top k candidates
                for(int i = 0; i < all_candidates.size(); ++i){
                    if(vertices.size() >= max_delta0) break;
                    auto cand = all_candidates[i];
                    int *data = (int *) get_linklist0(cand.second);
                    size_t size = getListCount((linklistsizeint*)data);
                    for (size_t j = 1; j <= size; j++) {
                        int candidate_id = *(data + j);
                        if(vertices.size() >= max_delta0) break;
                        if(visited_array[candidate_id] == visited_array_tag) continue;
                        visited_array[candidate_id] = visited_array_tag;
                        if(vertices.find(candidate_id) == vertices.end()){
                            char *currObj1 = (getDataByInternalId(candidate_id));
                            dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                            if(dist <= bound){
                                vertices.insert(candidate_id);
                                fc->candidates.push_back(candidate_id);
                                fc->candidates_dists.push_back(dist);
                            }
                        }
                    }
                }

            }
        
            induce_subgraph_norm(fc->candidates, vertices, fc->steiner_subgraph, max_delta0, k, fc->cut);

            vector<int>topk_ids(200, 0);
            for(int i = 0 ; i < topk_ids.size(); ++i){
                topk_ids[i] = all_candidates[i].second;
            }
            visited_list_pool_->releaseVisitedList(vl);
            return topk_ids;
        }

        vector<int>
        searchBaseLayer4CandListAndMaxSubgraphGamma(tableint ep_id, const void *data_point, float gamma, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList(); 
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;
            int k = 50;
            int max_delta0 = 1000;

            // top_candidates - the result set R
            vector<pair<dist_t, tableint>> all_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;

            int cur_window = 0;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if (topk_candidates.size() >= k && -current_node_pair.first > lower_bound * (1 + gamma)) {
                    break;
                }
                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;

                all_candidates.emplace_back(-current_node_pair.first, current_node_id);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                // bool update_flag = false;
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                        candidate_set.emplace(-dist, candidate_id);
                            if(topk_candidates.size() < k || dist < topk_candidates.top().first ){
                                
                                topk_candidates.emplace(dist, candidate_id);
                                // update_flag = true;
                                if(topk_candidates.size() > k){
                                    topk_candidates.pop();
                                    lower_bound = topk_candidates.top().first;
                                }
                            }
                    }
                }    
            }          

            lower_bound = topk_candidates.top().first * (1 + 0.15);
            fc->converge_ndc = ndc;
            fc->candidates.clear();
            fc->candidates_dists.clear();
            int num_popped = all_candidates.size(), candidate_size = candidate_set.size();
            sort(all_candidates.begin(), all_candidates.end());
            
            while(all_candidates.size() < max_delta0 + num_popped && !candidate_set.empty()){
                all_candidates.emplace_back(-candidate_set.top().first, candidate_set.top().second);
                candidate_set.pop();
            }

            // sort by distance
            sort(all_candidates.begin(), all_candidates.end());
            if(all_candidates.size() > max_delta0)
                all_candidates.resize(max_delta0);

            unordered_set<int> vertices;
            for(auto p : all_candidates){
                if(p.first > lower_bound) break;
                vertices.insert(p.second);
                fc->candidates.push_back(p.second);
                fc->candidates_dists.push_back(p.first);
            }

            // if(all_candidates.size() < max_delta0){
            //     auto bound = all_candidates[min(num_popped + int(candidate_size*0.5), candidate_size)].first;
            //     // add the 1-hop neighbors of the top k candidates
            //     for(int i = 0; i < all_candidates.size(); ++i){
            //         if(vertices.size() >= max_delta0) break;
            //         auto cand = all_candidates[i];
            //         int *data = (int *) get_linklist0(cand.second);
            //         size_t size = getListCount((linklistsizeint*)data);
            //         for (size_t j = 1; j <= size; j++) {
            //             int candidate_id = *(data + j);
            //             if(vertices.size() >= max_delta0) break;
            //             if(visited_array[candidate_id] == visited_array_tag) continue;
            //             visited_array[candidate_id] = visited_array_tag;
            //             if(vertices.find(candidate_id) == vertices.end()){
            //                 char *currObj1 = (getDataByInternalId(candidate_id));
            //                 dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
            //                 if(dist <= bound){
            //                     vertices.insert(candidate_id);
            //                     fc->candidates.push_back(candidate_id);
            //                     fc->candidates_dists.push_back(dist);
            //                 }
            //             }
            //         }
            //     }
            // }
        
            induce_subgraph_norm(fc->candidates, vertices, fc->steiner_subgraph, max_delta0, k, fc->cut);

            vector<int>topk_ids(200, 0);
            for(int i = 0 ; i < topk_ids.size() && i < all_candidates.size(); ++i){
                topk_ids[i] = all_candidates[i].second;
            }
            visited_list_pool_->releaseVisitedList(vl);
            return topk_ids;
        }


       vector<int>
        searchBaseLayer4CandListAndMaxSubgraphAdapt(tableint ep_id, const void *data_point, int ef, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;
            int max_delta0=1000;
            int k = 50;

            // top_candidates - the result set R
            vector<pair<dist_t, tableint>> all_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;

            int cur_window = 0;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if (topk_candidates.size() >= k && -current_node_pair.first > lower_bound) {
                    break;
                }
                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;

                all_candidates.emplace_back(-current_node_pair.first, current_node_id);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                // bool update_flag = false;
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                            
                            if(topk_candidates.size() < ef || dist < topk_candidates.top().first){
                                candidate_set.emplace(-dist, candidate_id);
                                topk_candidates.emplace(dist, candidate_id);
                                // update_flag = true;
                                if(topk_candidates.size() > ef){
                                    topk_candidates.pop();
                                    lower_bound = topk_candidates.top().first;
                                }

                            }
                    }
                }    
            }          

            fc->candidates.clear();
            fc->candidates_dists.clear();
            int num_popped = all_candidates.size();
            int cur_ndc = ndc;
            int candidate_size = candidate_set.size();
            
            while(all_candidates.size() < max_delta0 + num_popped && !candidate_set.empty()){
                all_candidates.emplace_back(-candidate_set.top().first, candidate_set.top().second);
                candidate_set.pop();
            }


            // dist_t bound = all_candidates.back().first;
            auto bound = all_candidates[min(num_popped + int(candidate_size*0.5), candidate_size)].first;

            // sort by distance
            sort(all_candidates.begin(), all_candidates.end());
            if(all_candidates.size() > max_delta0)
                all_candidates.resize(max_delta0);

            unordered_set<int> all_candidates_set;
            for(auto p : all_candidates){
                all_candidates_set.insert(p.second);
            }


            vector<pair<dist_t, tableint>> final_candidates;
            unordered_set<int> vertices;
            for(int i = 0 ; i < min(200, int(all_candidates.size())); ++i){
                final_candidates.emplace_back(all_candidates[i]);
                vertices.insert(all_candidates[i].second);
            }

            // auto bound = all_candidates[200].first;
            vector<pair<dist_t, tableint>> structure_candidates;
            
            // for(int i = 0 ; i < k; ++i){
            //     auto p = all_candidates[i];
            //     structure_candidates.emplace_back(p);
            //     vertices.insert(p.second);
            // }
            int num1 = 0, num2 = 0;
            for(int i = 0; i < 50; ++i){
                // 1-hop neighbors
                auto cand = all_candidates[i];
                int *data = (int *) get_linklist0(cand.second);
                size_t size = getListCount((linklistsizeint*)data);
                for (size_t j = 1; j <= size; j++) {
                    int neighbor_id = *(data + j);
                    if(visited_array[neighbor_id] == visited_array_tag && all_candidates_set.find(neighbor_id) != all_candidates_set.end()){
                        continue;
                    }
                    if(visited_array[neighbor_id] != visited_array_tag){
                        ++ndc;
                        visited_array[neighbor_id] = visited_array_tag;}
                        char *currObj1 = (getDataByInternalId(neighbor_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        // ++ndc;
                        if( dist < bound && vertices.find(neighbor_id) == vertices.end()){
                            final_candidates.emplace_back(dist, neighbor_id);
                            vertices.insert(neighbor_id);
                            ++num1;
                        }
                    // }
                }
            }

            for(int i = 0; i < 10 ; ++i){
                auto cand = all_candidates[i];
                // iterate all its 2-hop neighbors
                int *data = (int *) get_linklist0(cand.second);
                size_t size = getListCount((linklistsizeint*)data);
                for (size_t j = 1; j <= size; j++) {
                    int neighbor_id = *(data + j);
                    // 2-hop
                    int *data2 = (int *) get_linklist0(neighbor_id);
                    size_t size2 = getListCount((linklistsizeint*)data2);
                    for (size_t m = 1; m <= size2; m++) {
                        int neighbor2_id = *(data2 + m);
                    if(visited_array[neighbor2_id] == visited_array_tag && all_candidates_set.find(neighbor2_id) != all_candidates_set.end()){
                        continue;
                    }

                        if(visited_array[neighbor2_id] != visited_array_tag){
                            ++ndc;
                            visited_array[neighbor2_id] = visited_array_tag;}
                            char *currObj1 = (getDataByInternalId(neighbor2_id));
                            dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                            // ++ndc;
                            // if(dist < bound && vertices.find(neighbor2_id) == vertices.end()){
                            if(dist < bound && vertices.find(neighbor2_id) == vertices.end()){
                                final_candidates.emplace_back(dist, neighbor2_id);
                                vertices.insert(neighbor2_id);
                                ++num2;
                            }
                        // }
                    }
                }
            }

            // insert structure candidates
            int new_visited_points = ndc - cur_ndc;
            int overlapped = 0;
            for(int i = 200; i < min(int(final_candidates.size()), max_delta0); ++i){
                if(all_candidates_set.find(final_candidates[i].second) != all_candidates_set.end()){
                    overlapped++;
                }
            }
            float ratio = float(overlapped) / min(int(final_candidates.size()), max_delta0);

            int cur = 200;
            while(final_candidates.size() < max_delta0 && cur < max_delta0 && cur < all_candidates.size()){
                auto cand = all_candidates[cur++];
                if(vertices.find(cand.second) == vertices.end()){
                    final_candidates.emplace_back(cand);
                    vertices.insert(cand.second);
                }
            }

            vertices.clear();
            for(int i = 0 ; i < min(int(final_candidates.size()),max_delta0); ++i){
                auto p = final_candidates[i];
                fc->candidates.push_back(p.second);
                vertices.insert(p.second);
                fc->candidates_dists.push_back(p.first);
            }
            
            // for(int i = k ; i < all_candidates.size() && structure_candidates.size() < max_delta0; ++i){
            //     auto p = all_candidates[i];
            //     if(vertices.find(p.second) == vertices.end()){
            //         structure_candidates.emplace_back(p);
            //         vertices.insert(p.second);
            //     }
            // }

            // sort(structure_candidates.begin(), structure_candidates.end());

            // vertices.clear();
            // for(auto p : structure_candidates){
            //     // vertices.insert(p.second);
            //     fc->candidates.push_back(p.second);
            //     fc->candidates_dists.push_back(p.first);
            // }
        
            induce_subgraph_norm(fc->candidates, vertices, fc->steiner_subgraph, max_delta0, k, fc->cut);
            fc->converge_ndc = ndc;

            sort(final_candidates.begin(), final_candidates.end());
            vector<int>topk_ids(200, 0);
            for(int i = 0 ; i < topk_ids.size(); ++i){
                topk_ids[i] = final_candidates[i].second;
            }
            visited_list_pool_->releaseVisitedList(vl);
            return topk_ids;
        }


        vector<int>
        searchBaseLayer4CandListAndMaxSubgraphFlann(tableint ep_id, const void *data_point, int ef, int max_flann_candidates,
                                                    vector<int>& partition_indices, vector<vector<int>>& inverted_list,
                                                    FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;
            int max_delta0=1000;
            int k = 50;

            // top_candidates - the result set R
            vector<pair<dist_t, tableint>> all_candidates, flann_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;


            int cur_window = 0;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if (topk_candidates.size() >= k && -current_node_pair.first > lower_bound) {
                    break;
                }
                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;

                all_candidates.emplace_back(-current_node_pair.first, current_node_id);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                // bool update_flag = false;
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                            candidate_set.emplace(-dist, candidate_id);
                            if(topk_candidates.size() < ef || dist < topk_candidates.top().first){
                                topk_candidates.emplace(dist, candidate_id);
                                // update_flag = true;
                                if(topk_candidates.size() > ef){
                                    topk_candidates.pop();
                                    lower_bound = topk_candidates.top().first;
                                }

                            }
                    }
                }    
            }          

            fc->converge_ndc = ndc;
            fc->candidates.clear();
            fc->candidates_dists.clear();
            int num_popped = all_candidates.size();
            
            while(all_candidates.size() < max_delta0 + num_popped && !candidate_set.empty()){
                all_candidates.emplace_back(-candidate_set.top().first, candidate_set.top().second);
                candidate_set.pop();
            }

            // sort by distance
            sort(all_candidates.begin(), all_candidates.end());
            all_candidates.resize(max_delta0);

            unordered_set<int>checked_partitions;
            int cur_flann_cand = 0, cur_pointer = 0;
            while(cur_flann_cand < max_flann_candidates && cur_pointer < all_candidates.size()){
                int cur_partition = partition_indices[cur_flann_cand];
                if(checked_partitions.find(cur_partition) == checked_partitions.end()){
                    checked_partitions.insert(cur_partition);
                    auto partition = inverted_list[cur_partition];
                    for(auto &p: partition){
                        if(visited_array[p] != visited_array_tag){
                            char *currObj1 = (getDataByInternalId(p));
                            dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                            flann_candidates.emplace_back(dist, p);
                            cur_flann_cand++;
                            if(cur_flann_cand >= max_flann_candidates) break;
                        }
                    }
                }
                cur_pointer++;
            }
            sort(flann_candidates.begin(), flann_candidates.end());

            // insert flann candidates to all_candidates
            for(auto &p: flann_candidates){
                all_candidates.emplace_back(p);
            }
            sort(all_candidates.begin(), all_candidates.end());
            all_candidates.resize(max_delta0);

            unordered_set<int> vertices;
            for(auto p : all_candidates){
                vertices.insert(p.second);
                fc->candidates.push_back(p.second);
                fc->candidates_dists.push_back(p.first);
            }
        
            induce_subgraph_norm(fc->candidates, vertices, fc->steiner_subgraph, max_delta0, k, fc->cut);

            vector<int>topk_ids(200, 0);
            for(int i = 0 ; i < topk_ids.size(); ++i){
                topk_ids[i] = all_candidates[i].second;
            }
            visited_list_pool_->releaseVisitedList(vl);
            return topk_ids;
        }

        vector<int>
        searchBaseLayer4CandListAndMaxSubgraphFlannPlus(tableint ep_id, const void *data_point, int ef, int max_flann_candidates,
                                                    vector<int>& partition_indices, vector<vector<int>>& inverted_list,
                                                    vector<int>& partitions,
                                                    FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;
            int max_delta0=1000;
            int k = 50;

            // top_candidates - the result set R
            vector<pair<dist_t, tableint>> all_candidates, flann_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            topk_candidates.emplace(dist, ep_id);
            dist_t lower_bound = dist + 1;
            visited_array[ep_id] = visited_array_tag;


            int cur_window = 0;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if (topk_candidates.size() >= k && -current_node_pair.first > lower_bound) {
                    break;
                }
                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;

                all_candidates.emplace_back(-current_node_pair.first, current_node_id);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                // bool update_flag = false;
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                            candidate_set.emplace(-dist, candidate_id);
                            if(topk_candidates.size() < ef || dist < topk_candidates.top().first){
                                topk_candidates.emplace(dist, candidate_id);
                                // update_flag = true;
                                if(topk_candidates.size() > ef){
                                    topk_candidates.pop();
                                    lower_bound = topk_candidates.top().first;
                                }

                            }
                    }
                }    
            }          

            fc->converge_ndc = ndc;
            fc->candidates.clear();
            fc->candidates_dists.clear();
            int num_popped = all_candidates.size();
            
            while(all_candidates.size() < max_delta0 + num_popped && !candidate_set.empty()){
                all_candidates.emplace_back(-candidate_set.top().first, candidate_set.top().second);
                candidate_set.pop();
            }

            // sort by distance
            sort(all_candidates.begin(), all_candidates.end());
            all_candidates.resize(max_delta0);

            // unordered_set<int>checked_partitions;
            int cur_flann_cand = 0, cur_pointer = 0;
            // while(cur_flann_cand < max_flann_candidates && cur_pointer < all_candidates.size()){
            //     int cur_partition = partition_indices[cur_flann_cand];
            //     if(checked_partitions.find(cur_partition) == checked_partitions.end()){
            //         checked_partitions.insert(cur_partition);
            //         auto partition = inverted_list[cur_partition];
            //         for(auto &p: partition){
            //             if(visited_array[p] != visited_array_tag){
            //                 char *currObj1 = (getDataByInternalId(p));
            //                 dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
            //                 flann_candidates.emplace_back(dist, p);
            //                 cur_flann_cand++;
            //                 if(cur_flann_cand >= max_flann_candidates) break;
            //             }
            //         }
            //     }
            //     cur_pointer++;
            // }
            for(int i = 0; i < partitions.size() && cur_flann_cand < max_flann_candidates; ++i){
                int cur_partition = partitions[i];
                auto partition = inverted_list[cur_partition];
                for(auto &p: partition){
                    if(visited_array[p] != visited_array_tag){
                        char *currObj1 = (getDataByInternalId(p));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        flann_candidates.emplace_back(dist, p);
                        cur_flann_cand++;
                        if(cur_flann_cand >= max_flann_candidates) break;
                    }
                }
            }
            sort(flann_candidates.begin(), flann_candidates.end());

            // insert flann candidates to all_candidates
            for(auto &p: flann_candidates){
                all_candidates.emplace_back(p);
            }
            sort(all_candidates.begin(), all_candidates.end());
            all_candidates.resize(max_delta0);

            unordered_set<int> vertices;
            for(auto p : all_candidates){
                vertices.insert(p.second);
                fc->candidates.push_back(p.second);
                fc->candidates_dists.push_back(p.first);
            }
        
            induce_subgraph_norm(fc->candidates, vertices, fc->steiner_subgraph, max_delta0, k, fc->cut);

            vector<int>topk_ids(200, 0);
            for(int i = 0 ; i < topk_ids.size(); ++i){
                topk_ids[i] = all_candidates[i].second;
            }
            visited_list_pool_->releaseVisitedList(vl);
            return topk_ids;
        }

        void
        searchBaseLayer4ConvergeCurves(tableint ep_id, const void *data_point, std::unordered_set<size_t>& gt, 
                                        int recall_target, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1, k = gt.size();
            int cur_recall = 0;

            // top_candidates - the result set R
            // std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            topk_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);

            visited_array[ep_id] = visited_array_tag;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
                fc->converge_hop_distances.push_back(-current_node_pair.first);

                // if ((-current_node_pair.first) > lowerBound) {
                //     break;
                // }
                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                        // if (top_candidates.size() < ef || lowerBound > dist) {                      
                            candidate_set.emplace(-dist, candidate_id);
                            // top_candidates.emplace(dist, candidate_id);
                            if(topk_candidates.size() < k || dist < topk_candidates.top().first){
                                topk_candidates.emplace(dist, candidate_id);
                                if(topk_candidates.size() > k)
                                    topk_candidates.pop();
                                if(gt.find(candidate_id) != gt.end()){
                                    cur_recall++;
                                }
                            }
                    }
                }
                fc->converge_hop_ndcs.push_back(ndc);
                fc->converge_hop_recalls.push_back(cur_recall);
                if(cur_recall >= recall_target){
                    visited_list_pool_->releaseVisitedList(vl);
                    return;
                }                 

            }
            cerr << " not sufficient nn recalled!" << endl;
            visited_list_pool_->releaseVisitedList(vl);
            return;
        }


        template <bool has_deletions, bool collect_metrics=false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayernStep(tableint ep_id, const void *data_point, size_t nstep, size_t k, Metric* metric = nullptr) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            // top_candidates - the result set R
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t lowerBound;
            // Insert the entry point to the result and search set with its exact distance as a key. 
            if (!has_deletions || !isMarkedDeleted(ep_id)) {
#ifdef COUNT_DIST_TIME
                StopW stopw = StopW();
#endif
#ifndef ED2IP
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
#else
            dist_t dist = hnswlib::L2Sqr_by_IP(data_point, getDataByInternalId(ep_id), getExternalLabel(ep_id), dist_func_param_);
#endif

#ifdef COUNT_DIST_TIME
                adsampling::distance_time += stopw.getElapsedTimeMicro();
#endif          
                adsampling::tot_dist_calculation++;
                adsampling::tot_full_dist ++;
                metric->ndc++;
                lowerBound = dist;
                top_candidates.emplace(dist, ep_id);
                candidate_set.emplace(-dist, ep_id);
            } 
            else {
                lowerBound = std::numeric_limits<dist_t>::max();
                candidate_set.emplace(-lowerBound, ep_id);
            }

            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;
            int nhop = 0;

            // Iteratively generate candidates and conduct DCOs to maintain the result set R.
            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if(nhop > nstep){
                    break;
                }

                // When the smallest object in S has its distance larger than the largest in R, terminate the algorithm.
                if ((-current_node_pair.first) > lowerBound && (top_candidates.size() == k || has_deletions == false)) {
                    break;
                }
                candidate_set.pop();
                adsampling::tot_hops++;
                nhop++;
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);
                if(collect_metrics){
                    metric_hops++;
                    metric_distance_computations+=size;
                }

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        cnt_visit ++;
                        visited_array[candidate_id] = visited_array_tag;

                        // Conduct DCO with FDScanning wrt the N_ef th NN: 
                        // (1) calculate its exact distance 
                        // (2) compare it with the N_ef th distance (i.e., lowerBound)
                        char *currObj1 = (getDataByInternalId(candidate_id));
#ifdef COUNT_DIST_TIME
                        StopW stopw = StopW();
#endif
#ifndef ED2IP
            dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
#else
            dist_t dist = hnswlib::L2Sqr_by_IP(data_point, currObj1, getExternalLabel(candidate_id), dist_func_param_);
#endif
#ifdef COUNT_DIST_TIME
                        adsampling::distance_time += stopw.getElapsedTimeMicro();
#endif                  
                        adsampling::tot_full_dist++;
                        metric->ndc++;
                        if (top_candidates.size() < k || lowerBound > dist) {                      
                            candidate_set.emplace(-dist, candidate_id);
                            if (!has_deletions || !isMarkedDeleted(candidate_id))
                                top_candidates.emplace(dist, candidate_id);

                            if (top_candidates.size() > k)
                                top_candidates.pop();

                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                        }
                    }
                }
            }
            adsampling::tot_dist_calculation += cnt_visit;
            visited_list_pool_->releaseVisitedList(vl);
            return top_candidates;
        }

        template <bool has_deletions, bool collect_metrics=false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerST4Usage(tableint ep_id, const void *data_point, size_t ef) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            // top_candidates - the result set R
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t lowerBound;
            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            lowerBound = dist;
            top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);

            visited_array[ep_id] = visited_array_tag;

            // Iteratively generate candidates and conduct DCOs to maintain the result set R.
            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                // When the smallest object in S has its distance larger than the largest in R, terminate the algorithm.
                if ((-current_node_pair.first) > lowerBound) {
                    break;
                }
                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
            dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        if (top_candidates.size() < ef || lowerBound > dist) {                      
                            candidate_set.emplace(-dist, candidate_id);
                            top_candidates.emplace(dist, candidate_id);

                            if (top_candidates.size() > ef)
                                top_candidates.pop();

                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                        }
                    }
                }
            }
            visited_list_pool_->releaseVisitedList(vl);
            return top_candidates;
        }

        void
        searchBaseLayer4LAETLabel(tableint ep_id, const void *data_point, size_t nn, FeatureCollector* fc) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1;

            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            if(nn == ep_id){
                fc->ndc_until_1NN = 1;
            }

            candidate_set.emplace(-dist, ep_id);
            visited_array[ep_id] = visited_array_tag;

            // Iteratively generate candidates and conduct DCOs to maintain the result set R.
            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;
                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ndc++;
                        candidate_set.emplace(-dist, candidate_id);
                        if(nn == candidate_id){
                            visited_list_pool_->releaseVisitedList(vl);
                            fc->ndc_until_1NN = ndc;
                            return;
                        }
                        
                    }
                }
            }
            cerr << " 1nn not found." << endl;
            fc->ndc_until_1NN = ndc;
            visited_list_pool_->releaseVisitedList(vl);
        }

        int compute_recall(std::vector<size_t> &result, std::unordered_set<size_t>& gt) const{
            int ret = 0;
            for(int i = 0; i < result.size(); i++){
                if(gt.find(result[i]) != gt.end()){
                    ret++;
                }
            }
            return ret;
        }

        // int 
        // searchBaseLayer4SteinerLabel(tableint ep_id, const void *data_point, size_t ef, std::unordered_set<size_t>& gt, int recall_target) const {
        //     VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        //     vl_type *visited_array = vl->mass;
        //     vl_type visited_array_tag = vl->curV;
        //     int ndc = 1, k = gt.size();
        //     int cur_recall = 0;

        //     // top_candidates - the result set R
        //     std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
        //     std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
        //     // candidate_set  - the search set S
        //     std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

        //     dist_t lowerBound;
        //     // Insert the entry point to the result and search set with its exact distance as a key. 
        //     dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

        //     lowerBound = dist;
        //     top_candidates.emplace(dist, ep_id);
        //     candidate_set.emplace(-dist, ep_id);

        //     visited_array[ep_id] = visited_array_tag;

        //     // Iteratively generate candidates and conduct DCOs to maintain the result set R.
        //     while (!candidate_set.empty()) {
        //         std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

        //         // When the smallest object in S has its distance larger than the largest in R, terminate the algorithm.
        //         if ((-current_node_pair.first) > lowerBound) {
        //             break;
        //         }
        //         candidate_set.pop();
        //         // Fetch the smallest object in S. 
        //         tableint current_node_id = current_node_pair.second;
        //         int *data = (int *) get_linklist0(current_node_id);
        //         size_t size = getListCount((linklistsizeint*)data);

        //         // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
        //         for (size_t j = 1; j <= size; j++) {
        //             int candidate_id = *(data + j);
        //             if (!(visited_array[candidate_id] == visited_array_tag)) {
        //                 visited_array[candidate_id] = visited_array_tag;

        //                 char *currObj1 = (getDataByInternalId(candidate_id));
        //                 dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
        //                 ++ndc;
        //                 if (top_candidates.size() < ef || lowerBound > dist) {                      
        //                     candidate_set.emplace(-dist, candidate_id);
        //                     top_candidates.emplace(dist, candidate_id);
        //                     if(topk_candidates.size() < k || dist < topk_candidates.top().first){
        //                         topk_candidates.emplace(dist, candidate_id);
        //                         if(topk_candidates.size() > k)
        //                             topk_candidates.pop();
        //                         if(gt.find(candidate_id) != gt.end()){
        //                             cur_recall++;
        //                         }
        //                     }

        //                     if (top_candidates.size() > ef)
        //                         top_candidates.pop();

        //                     if (!top_candidates.empty())
        //                         lowerBound = top_candidates.top().first;
        //                 }
        //                 if(cur_recall >= recall_target){
        //                     visited_list_pool_->releaseVisitedList(vl);
        //                     return ndc;
        //                 }                 
        //             }
        //         }
        //     }
        //     cerr << " not sufficient nn recalled, increase ef!" << endl;
        //     visited_list_pool_->releaseVisitedList(vl);
        //     return -1;
        // }

       int 
        searchBaseLayer4SteinerLabel(tableint ep_id, const void *data_point, std::unordered_set<size_t>& gt, int recall_target, float max_knn_dist) const {
            if (endor_hierarchy) {
                // ENDOR labels use exactly the online heap and ID-based recall,
                // including the entry point and removing hits evicted from top-k.
                VisitedList* seen = visited_list_pool_->getFreeVisitedList();
                auto visited = seen->mass; auto tag = seen->curV;
                std::priority_queue<std::pair<dist_t, tableint>> topk;
                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> frontier;
                dist_t first = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
                topk.emplace(first, ep_id); frontier.emplace(-first, ep_id); visited[ep_id]=tag;
                int ndc=1, hits=gt.count(getExternalLabel(ep_id));
                auto finish = [&](int result) { visited_list_pool_->releaseVisitedList(seen); return result; };
                if (hits >= recall_target) return finish(ndc);
                while(!frontier.empty()) {
                    auto current=frontier.top().second; frontier.pop();
                    auto links=get_linklist0(current); auto ids=reinterpret_cast<tableint*>(links+1);
                    int count=getListCount(links);
                    for(int j=0;j<count;++j) {
                        tableint node=ids[j]; if(visited[node]==tag) continue; visited[node]=tag;
                        dist_t distance=fstdistfunc_(data_point,getDataByInternalId(node),dist_func_param_); ++ndc;
                        if(ndc>=200000) return finish(200000);
                        frontier.emplace(-distance,node);
                        if(topk.size()<gt.size() || distance<topk.top().first) {
                            topk.emplace(distance,node); hits+=gt.count(getExternalLabel(node));
                            if(topk.size()>gt.size()) {hits-=gt.count(getExternalLabel(topk.top().second));topk.pop();}
                        }
                        if(hits>=recall_target) return finish(ndc);
                    }
                }
                return finish(200000); // target never reached, excluded from regression
            }
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1, k = gt.size();
            int cur_recall = 0;

            // top_candidates - the result set R
            // std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            // candidate_set  - the search set S
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            // Insert the entry point to the result and search set with its exact distance as a key. 
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);

            // auto lowerBound = dist;
            // top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);

            visited_array[ep_id] = visited_array_tag;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                // if ((-current_node_pair.first) > lowerBound) {
                //     break;
                // }
                candidate_set.pop();
                // Fetch the smallest object in S. 
                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);
                // cerr << "current node: " << current_node_id << " dist: " << -current_node_pair.first << " size: " << size << endl;

                // Enumerate all the neighbors of the object and view them as candidates of KNNs. 
                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        // cerr << candidate_id << " " << dist << endl;
                        ++ndc;
                        if(ndc >= 200000){
                            visited_list_pool_->releaseVisitedList(vl);
                            return ndc;
                        }
                        // if (top_candidates.size() < ef || lowerBound > dist) {                      
                        candidate_set.emplace(-dist, candidate_id);
                        // top_candidates.emplace(dist, candidate_id);
                        if(topk_candidates.size() < k || dist <= topk_candidates.top().first){
                            topk_candidates.emplace(dist, candidate_id);
                            if(topk_candidates.size() > k)
                                topk_candidates.pop();
                            // Convert internal ID to external label for ground truth comparison
                            labeltype candidate_label = getExternalLabel(candidate_id);
                            if(gt.find(candidate_label) != gt.end() || dist <= max_knn_dist){
                                cur_recall++;
                            }
                            if(cur_recall >= recall_target){
                                visited_list_pool_->releaseVisitedList(vl);
                                return ndc;
                            }
                        }
                    }
                }
            }
            vector<int>topk;vector<float>topk_dist;
            while(topk_candidates.size() > 0){
                topk.push_back(topk_candidates.top().second);
                topk_dist.push_back(topk_candidates.top().first);
                topk_candidates.pop();
            }
            // reverse(topk.begin(), topk.end());
            // reverse(topk_dist.begin(), topk_dist.end());
            // vector<int>gt1; vector<float>gt_dist;
            // for(auto p: gt){
            //     gt1.push_back(p);
            //     char *currObj1 = (getDataByInternalId(p));
            //     dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
            //     gt_dist.push_back(dist);
            // }
            cerr << " not sufficient nn recalled!" << endl;
            visited_list_pool_->releaseVisitedList(vl);
            return ndc;
        }

        // Fork of searchBaseLayer4SteinerLabel that also emits periodic snapshots of the
        // bsf-KNN distance statistics so we can train a refinement model. Snapshots start
        // at the turning point (same moment ANNIE's first model fires) and repeat every
        // refine_step new distance computations. Each emitted row holds 9 dynamic values:
        //   [snapshot_ndc, closest, furthest, avg, var, median, p25, p75, ratio]
        // (model1_prediction is appended by the driver since this function doesn't know it).
        int
        searchBaseLayer4LabelWithSnapshots(
            tableint ep_id, const void *data_point,
            std::unordered_set<size_t>& gt, int recall_target, float max_knn_dist,
            int update_threshold, int window_size, int refine_step,
            std::vector<std::vector<double>>* snapshots) const {

            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            int ndc = 1, k = (int)gt.size();
            int cur_recall = 0;

            std::priority_queue<dist_t, std::vector<dist_t>> topkk_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> topk_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            candidate_set.emplace(-dist, ep_id);
            visited_array[ep_id] = visited_array_tag;

            std::vector<float> hop_dists;
            bool tp_reached = false;
            int ndc_since_snapshot = 0;

            auto emit_snapshot = [&]() {
                if ((int)topk_candidates.size() < k) return;  // not enough to compute stats
                double closest, furthest, avg, median, var, p25, p75;
                DARTH_dist_feature_computer(topk_candidates, k, &closest, &furthest, &avg, &median, &var, &p25, &p75);
                double ratio = (furthest > 0) ? (closest / furthest) : 0.0;
                snapshots->push_back({(double)ndc, closest, furthest, avg, var, median, p25, p75, ratio});
            };

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
                candidate_set.pop();
                tableint current_node_id = current_node_pair.second;
                hop_dists.emplace_back(-current_node_pair.first);

                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);

                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t d = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        ++ndc;
                        if (tp_reached) ++ndc_since_snapshot;
                        if (ndc >= 200000) {
                            visited_list_pool_->releaseVisitedList(vl);
                            return ndc;
                        }

                        candidate_set.emplace(-d, candidate_id);
                        if ((int)topk_candidates.size() < k || d <= topk_candidates.top().first) {
                            topk_candidates.emplace(d, candidate_id);
                            if ((int)topk_candidates.size() > k) topk_candidates.pop();
                            labeltype candidate_label = getExternalLabel(candidate_id);
                            if (gt.find(candidate_label) != gt.end() || d <= max_knn_dist) {
                                cur_recall++;
                            }
                            if (cur_recall >= recall_target) {
                                visited_list_pool_->releaseVisitedList(vl);
                                return ndc;
                            }
                        }
                        // Mirror the ANNIE inference loop: topkk_candidates only updates pre-TP.
                        if (!tp_reached && ((int)topkk_candidates.size() < update_threshold || d < topkk_candidates.top())) {
                            topkk_candidates.emplace(d);
                            if ((int)topkk_candidates.size() > update_threshold) topkk_candidates.pop();
                        }
                    }
                }

                if (!tp_reached && (int)topkk_candidates.size() >= update_threshold
                    && reach_turning_point(topk_candidates, topkk_candidates.top(), hop_dists, k, window_size)) {
                    tp_reached = true;
                    ndc_since_snapshot = 0;
                    emit_snapshot();
                } else if (tp_reached && ndc_since_snapshot >= refine_step) {
                    ndc_since_snapshot = 0;
                    emit_snapshot();
                }
            }

            cerr << " not sufficient nn recalled!" << endl;
            visited_list_pool_->releaseVisitedList(vl);
            return ndc;
        }

        void getNeighborsByHeuristic2(
                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        const size_t M) {
            if (top_candidates.size() < M) {
                return;
            }

            std::priority_queue<std::pair<dist_t, tableint>> queue_closest;
            std::vector<std::pair<dist_t, tableint>> return_list;
            while (top_candidates.size() > 0) {
                queue_closest.emplace(-top_candidates.top().first, top_candidates.top().second);
                top_candidates.pop();
            }

            while (queue_closest.size()) {
                if (return_list.size() >= M)
                    break;
                std::pair<dist_t, tableint> curent_pair = queue_closest.top();
                dist_t dist_to_query = -curent_pair.first;
                queue_closest.pop();
                bool good = true;

                for (std::pair<dist_t, tableint> second_pair : return_list) {
                    dist_t curdist =
                            fstdistfunc_(getDataByInternalId(second_pair.second),
                                         getDataByInternalId(curent_pair.second),
                                         dist_func_param_);;
                    if (curdist < dist_to_query) {
                        good = false;
                        break;
                    }
                }
                if (good) {
                    return_list.push_back(curent_pair);
                }
            }

            for (std::pair<dist_t, tableint> curent_pair : return_list) {
                top_candidates.emplace(-curent_pair.first, curent_pair.second);
            }
        }

        void getNeighborsByHeuristic2Alpha(
                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        const size_t M) {
            if (top_candidates.size() < M) {
                return;
            }

            std::priority_queue<std::pair<dist_t, tableint>> queue_closest;
            std::vector<std::pair<dist_t, tableint>> return_list;
            while (top_candidates.size() > 0) {
                queue_closest.emplace(-top_candidates.top().first, top_candidates.top().second);
                top_candidates.pop();
            }

            while (queue_closest.size()) {
                if (return_list.size() >= M)
                    break;
                std::pair<dist_t, tableint> curent_pair = queue_closest.top();
                dist_t dist_to_query = -curent_pair.first;
                queue_closest.pop();
                bool good = true;

                for (std::pair<dist_t, tableint> second_pair : return_list) {
                    dist_t curdist =
                            fstdistfunc_(getDataByInternalId(second_pair.second),
                                         getDataByInternalId(curent_pair.second),
                                         dist_func_param_);;
                    if (curdist < alpha * dist_to_query) {
                        good = false;
                        break;
                    }
                }
                if (good) {
                    return_list.push_back(curent_pair);
                }
            }

            for (std::pair<dist_t, tableint> curent_pair : return_list) {
                top_candidates.emplace(-curent_pair.first, curent_pair.second);
            }
        }


        void getNeighborsRandom(
                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        const size_t M) {
            if (top_candidates.size() < M) {
                return;
            }

            std::priority_queue<std::pair<dist_t, tableint>> queue_closest;
            std::vector<std::pair<dist_t, tableint>> return_list;
            while (top_candidates.size() > 0) {
                queue_closest.emplace(-top_candidates.top().first, top_candidates.top().second);
                top_candidates.pop();
            }

            int cnt = 0;
            float random_ratio = dis(gen);
            int random_num = ceil(random_ratio * M);

            while (queue_closest.size()) {
                if (return_list.size() >= random_num)
                    break;
                std::pair<dist_t, tableint> curent_pair = queue_closest.top();
                dist_t dist_to_query = -curent_pair.first;
                queue_closest.pop();
                bool good = true;

                // if(cnt %3 != 0) good = false;
                // cnt++;

                if (good) {
                    return_list.push_back(curent_pair);
                }
            }

            for (std::pair<dist_t, tableint> curent_pair : return_list) {
                top_candidates.emplace(-curent_pair.first, curent_pair.second);
            }
        }

        void getNeighborsNearest(
                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        const size_t M) {
            if (top_candidates.size() < M) {
                return;
            }

            std::priority_queue<std::pair<dist_t, tableint>> queue_closest;
            std::vector<std::pair<dist_t, tableint>> return_list;
            while (top_candidates.size() > 0) {
                queue_closest.emplace(-top_candidates.top().first, top_candidates.top().second);
                top_candidates.pop();
            }


            while (queue_closest.size()) {
                if (return_list.size() >= M)
                    break;
                std::pair<dist_t, tableint> curent_pair = queue_closest.top();
                dist_t dist_to_query = -curent_pair.first;
                queue_closest.pop();
                bool good = true;

                if (good) {
                    return_list.push_back(curent_pair);
                }
            }

            for (std::pair<dist_t, tableint> curent_pair : return_list) {
                top_candidates.emplace(-curent_pair.first, curent_pair.second);
            }
        }


        linklistsizeint *get_linklist0(tableint internal_id) const {
            return (linklistsizeint *) (data_level0_memory_ + internal_id * size_data_per_element_ + offsetLevel0_);
        };

        linklistsizeint *get_linklist0(tableint internal_id, char *data_level0_memory_) const {
            return (linklistsizeint *) (data_level0_memory_ + internal_id * size_data_per_element_ + offsetLevel0_);
        };

        linklistsizeint *get_linklist(tableint internal_id, int level) const {
            return (linklistsizeint *) (linkLists_[internal_id] + (level - 1) * size_links_per_element_);
        };

        linklistsizeint *get_linklist_at_level(tableint internal_id, int level) const {
            return level == 0 ? get_linklist0(internal_id) : get_linklist(internal_id, level);
        };

        tableint mutuallyConnectNewElement(const void *data_point, tableint cur_c,
                                       std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        int level, bool isUpdate) {
            size_t Mcurmax = level ? maxM_ : maxM0_;
            getNeighborsByHeuristic2(top_candidates, M_);
            if (top_candidates.size() > M_)
                throw std::runtime_error("Should be not be more than M_ candidates returned by the heuristic");

            std::vector<tableint> selectedNeighbors;
            selectedNeighbors.reserve(M_);
            while (top_candidates.size() > 0) {
                selectedNeighbors.push_back(top_candidates.top().second);
                top_candidates.pop();
            }

            tableint next_closest_entry_point = selectedNeighbors.back();

            {
                linklistsizeint *ll_cur;
                if (level == 0)
                    ll_cur = get_linklist0(cur_c);
                else
                    ll_cur = get_linklist(cur_c, level);

                if (*ll_cur && !isUpdate) {
                    throw std::runtime_error("The newly inserted element should have blank link list");
                }
                setListCount(ll_cur,selectedNeighbors.size());
                tableint *data = (tableint *) (ll_cur + 1);
                for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
                    if (data[idx] && !isUpdate)
                        throw std::runtime_error("Possible memory corruption");
                    if (level > element_levels_[selectedNeighbors[idx]])
                        throw std::runtime_error("Trying to make a link on a non-existent level");

                    data[idx] = selectedNeighbors[idx];

                }
            }

            for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {

                std::unique_lock <std::mutex> lock(link_list_locks_[selectedNeighbors[idx]]);

                linklistsizeint *ll_other;
                if (level == 0)
                    ll_other = get_linklist0(selectedNeighbors[idx]);
                else
                    ll_other = get_linklist(selectedNeighbors[idx], level);

                size_t sz_link_list_other = getListCount(ll_other);

                if (sz_link_list_other > Mcurmax)
                    throw std::runtime_error("Bad value of sz_link_list_other");
                if (selectedNeighbors[idx] == cur_c)
                    throw std::runtime_error("Trying to connect an element to itself");
                if (level > element_levels_[selectedNeighbors[idx]])
                    throw std::runtime_error("Trying to make a link on a non-existent level");

                tableint *data = (tableint *) (ll_other + 1);

                bool is_cur_c_present = false;
                if (isUpdate) {
                    for (size_t j = 0; j < sz_link_list_other; j++) {
                        if (data[j] == cur_c) {
                            is_cur_c_present = true;
                            break;
                        }
                    }
                }

                // If cur_c is already present in the neighboring connections of `selectedNeighbors[idx]` then no need to modify any connections or run the heuristics.
                if (!is_cur_c_present) {
                    if (sz_link_list_other < Mcurmax) {
                        data[sz_link_list_other] = cur_c;
                        setListCount(ll_other, sz_link_list_other + 1);
                    } else {
                        // finding the "weakest" element to replace it with the new one
                        dist_t d_max = fstdistfunc_(getDataByInternalId(cur_c), getDataByInternalId(selectedNeighbors[idx]),
                                                    dist_func_param_);
                        // Heuristic:
                        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                        candidates.emplace(d_max, cur_c);

                        for (size_t j = 0; j < sz_link_list_other; j++) {
                            candidates.emplace(
                                    fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(selectedNeighbors[idx]),
                                                 dist_func_param_), data[j]);
                        }

                        getNeighborsByHeuristic2(candidates, Mcurmax);

                        int indx = 0;
                        while (candidates.size() > 0) {
                            data[indx] = candidates.top().second;
                            candidates.pop();
                            indx++;
                        }

                        setListCount(ll_other, indx);
                        // Nearest K:
                        /*int indx = -1;
                        for (int j = 0; j < sz_link_list_other; j++) {
                            dist_t d = fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(rez[idx]), dist_func_param_);
                            if (d > d_max) {
                                indx = j;
                                d_max = d;
                            }
                        }
                        if (indx >= 0) {
                            data[indx] = cur_c;
                        } */
                    }
                }
            }

            return next_closest_entry_point;
        }

        tableint mutuallyConnectNewElementAlpha(const void *data_point, tableint cur_c,
                                       std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        int level, bool isUpdate) {
            size_t Mcurmax = level ? maxM_ : maxM0_;
            getNeighborsByHeuristic2Alpha(top_candidates, M_);
            if (top_candidates.size() > M_)
                throw std::runtime_error("Should be not be more than M_ candidates returned by the heuristic");

            std::vector<tableint> selectedNeighbors;
            selectedNeighbors.reserve(M_);
            while (top_candidates.size() > 0) {
                selectedNeighbors.push_back(top_candidates.top().second);
                top_candidates.pop();
            }

            tableint next_closest_entry_point = selectedNeighbors.back();

            {
                linklistsizeint *ll_cur;
                if (level == 0)
                    ll_cur = get_linklist0(cur_c);
                else
                    ll_cur = get_linklist(cur_c, level);

                if (*ll_cur && !isUpdate) {
                    throw std::runtime_error("The newly inserted element should have blank link list");
                }
                setListCount(ll_cur,selectedNeighbors.size());
                tableint *data = (tableint *) (ll_cur + 1);
                for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
                    if (data[idx] && !isUpdate)
                        throw std::runtime_error("Possible memory corruption");
                    if (level > element_levels_[selectedNeighbors[idx]])
                        throw std::runtime_error("Trying to make a link on a non-existent level");

                    data[idx] = selectedNeighbors[idx];

                }
            }

            for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {

                std::unique_lock <std::mutex> lock(link_list_locks_[selectedNeighbors[idx]]);

                linklistsizeint *ll_other;
                if (level == 0)
                    ll_other = get_linklist0(selectedNeighbors[idx]);
                else
                    ll_other = get_linklist(selectedNeighbors[idx], level);

                size_t sz_link_list_other = getListCount(ll_other);

                if (sz_link_list_other > Mcurmax)
                    throw std::runtime_error("Bad value of sz_link_list_other");
                if (selectedNeighbors[idx] == cur_c)
                    throw std::runtime_error("Trying to connect an element to itself");
                if (level > element_levels_[selectedNeighbors[idx]])
                    throw std::runtime_error("Trying to make a link on a non-existent level");

                tableint *data = (tableint *) (ll_other + 1);

                bool is_cur_c_present = false;
                if (isUpdate) {
                    for (size_t j = 0; j < sz_link_list_other; j++) {
                        if (data[j] == cur_c) {
                            is_cur_c_present = true;
                            break;
                        }
                    }
                }

                // If cur_c is already present in the neighboring connections of `selectedNeighbors[idx]` then no need to modify any connections or run the heuristics.
                if (!is_cur_c_present) {
                    if (sz_link_list_other < Mcurmax) {
                        data[sz_link_list_other] = cur_c;
                        setListCount(ll_other, sz_link_list_other + 1);
                    } else {
                        // finding the "weakest" element to replace it with the new one
                        dist_t d_max = fstdistfunc_(getDataByInternalId(cur_c), getDataByInternalId(selectedNeighbors[idx]),
                                                    dist_func_param_);
                        // Heuristic:
                        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                        candidates.emplace(d_max, cur_c);

                        for (size_t j = 0; j < sz_link_list_other; j++) {
                            candidates.emplace(
                                    fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(selectedNeighbors[idx]),
                                                 dist_func_param_), data[j]);
                        }

                        getNeighborsByHeuristic2Alpha(candidates, Mcurmax);

                        int indx = 0;
                        while (candidates.size() > 0) {
                            data[indx] = candidates.top().second;
                            candidates.pop();
                            indx++;
                        }

                        setListCount(ll_other, indx);
                        // Nearest K:
                        /*int indx = -1;
                        for (int j = 0; j < sz_link_list_other; j++) {
                            dist_t d = fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(rez[idx]), dist_func_param_);
                            if (d > d_max) {
                                indx = j;
                                d_max = d;
                            }
                        }
                        if (indx >= 0) {
                            data[indx] = cur_c;
                        } */
                    }
                }
            }

            return next_closest_entry_point;
        }


        tableint mutuallyConnectNewElementRandom(const void *data_point, tableint cur_c,
                                       std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        int level, bool isUpdate) {
            size_t Mcurmax = level ? maxM_ : maxM0_;
            getNeighborsRandom(top_candidates, M_);
            if (top_candidates.size() > M_)
                throw std::runtime_error("Should be not be more than M_ candidates returned by the heuristic");

            std::vector<tableint> selectedNeighbors;
            selectedNeighbors.reserve(M_);
            while (top_candidates.size() > 0) {
                selectedNeighbors.push_back(top_candidates.top().second);
                top_candidates.pop();
            }

            tableint next_closest_entry_point = selectedNeighbors.back();

            {
                linklistsizeint *ll_cur;
                if (level == 0)
                    ll_cur = get_linklist0(cur_c);
                else
                    ll_cur = get_linklist(cur_c, level);

                if (*ll_cur && !isUpdate) {
                    throw std::runtime_error("The newly inserted element should have blank link list");
                }
                setListCount(ll_cur,selectedNeighbors.size());
                tableint *data = (tableint *) (ll_cur + 1);
                for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
                    if (data[idx] && !isUpdate)
                        throw std::runtime_error("Possible memory corruption");
                    if (level > element_levels_[selectedNeighbors[idx]])
                        throw std::runtime_error("Trying to make a link on a non-existent level");

                    data[idx] = selectedNeighbors[idx];

                }
            }

            for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {

                std::unique_lock <std::mutex> lock(link_list_locks_[selectedNeighbors[idx]]);

                linklistsizeint *ll_other;
                if (level == 0)
                    ll_other = get_linklist0(selectedNeighbors[idx]);
                else
                    ll_other = get_linklist(selectedNeighbors[idx], level);

                size_t sz_link_list_other = getListCount(ll_other);

                if (sz_link_list_other > Mcurmax)
                    throw std::runtime_error("Bad value of sz_link_list_other");
                if (selectedNeighbors[idx] == cur_c)
                    throw std::runtime_error("Trying to connect an element to itself");
                if (level > element_levels_[selectedNeighbors[idx]])
                    throw std::runtime_error("Trying to make a link on a non-existent level");

                tableint *data = (tableint *) (ll_other + 1);

                bool is_cur_c_present = false;
                if (isUpdate) {
                    for (size_t j = 0; j < sz_link_list_other; j++) {
                        if (data[j] == cur_c) {
                            is_cur_c_present = true;
                            break;
                        }
                    }
                }

                // If cur_c is already present in the neighboring connections of `selectedNeighbors[idx]` then no need to modify any connections or run the heuristics.
                if (!is_cur_c_present) {
                    if (sz_link_list_other < Mcurmax) {
                        data[sz_link_list_other] = cur_c;
                        setListCount(ll_other, sz_link_list_other + 1);
                    } else {
                        // finding the "weakest" element to replace it with the new one
                        dist_t d_max = fstdistfunc_(getDataByInternalId(cur_c), getDataByInternalId(selectedNeighbors[idx]),
                                                    dist_func_param_);
                        // Heuristic:
                        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                        candidates.emplace(d_max, cur_c);

                        for (size_t j = 0; j < sz_link_list_other; j++) {
                            candidates.emplace(
                                    fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(selectedNeighbors[idx]),
                                                 dist_func_param_), data[j]);
                        }

                        getNeighborsRandom(candidates, Mcurmax);

                        int indx = 0;
                        while (candidates.size() > 0) {
                            data[indx] = candidates.top().second;
                            candidates.pop();
                            indx++;
                        }

                        setListCount(ll_other, indx);
                        // Nearest K:
                        /*int indx = -1;
                        for (int j = 0; j < sz_link_list_other; j++) {
                            dist_t d = fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(rez[idx]), dist_func_param_);
                            if (d > d_max) {
                                indx = j;
                                d_max = d;
                            }
                        }
                        if (indx >= 0) {
                            data[indx] = cur_c;
                        } */
                    }
                }
            }

            return next_closest_entry_point;
        }


        tableint mutuallyConnectNewElementNearest(const void *data_point, tableint cur_c,
                                       std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        int level, bool isUpdate) {
            size_t Mcurmax = level ? maxM_ : maxM0_;
            getNeighborsNearest(top_candidates, M_);
            if (top_candidates.size() > M_)
                throw std::runtime_error("Should be not be more than M_ candidates returned by the heuristic");

            std::vector<tableint> selectedNeighbors;
            selectedNeighbors.reserve(M_);
            while (top_candidates.size() > 0) {
                selectedNeighbors.push_back(top_candidates.top().second);
                top_candidates.pop();
            }

            tableint next_closest_entry_point = selectedNeighbors.back();

            {
                linklistsizeint *ll_cur;
                if (level == 0)
                    ll_cur = get_linklist0(cur_c);
                else
                    ll_cur = get_linklist(cur_c, level);

                if (*ll_cur && !isUpdate) {
                    throw std::runtime_error("The newly inserted element should have blank link list");
                }
                setListCount(ll_cur,selectedNeighbors.size());
                tableint *data = (tableint *) (ll_cur + 1);
                for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
                    if (data[idx] && !isUpdate)
                        throw std::runtime_error("Possible memory corruption");
                    if (level > element_levels_[selectedNeighbors[idx]])
                        throw std::runtime_error("Trying to make a link on a non-existent level");

                    data[idx] = selectedNeighbors[idx];

                }
            }

            for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {

                std::unique_lock <std::mutex> lock(link_list_locks_[selectedNeighbors[idx]]);

                linklistsizeint *ll_other;
                if (level == 0)
                    ll_other = get_linklist0(selectedNeighbors[idx]);
                else
                    ll_other = get_linklist(selectedNeighbors[idx], level);

                size_t sz_link_list_other = getListCount(ll_other);

                if (sz_link_list_other > Mcurmax)
                    throw std::runtime_error("Bad value of sz_link_list_other");
                if (selectedNeighbors[idx] == cur_c)
                    throw std::runtime_error("Trying to connect an element to itself");
                if (level > element_levels_[selectedNeighbors[idx]])
                    throw std::runtime_error("Trying to make a link on a non-existent level");

                tableint *data = (tableint *) (ll_other + 1);

                bool is_cur_c_present = false;
                if (isUpdate) {
                    for (size_t j = 0; j < sz_link_list_other; j++) {
                        if (data[j] == cur_c) {
                            is_cur_c_present = true;
                            break;
                        }
                    }
                }

                // If cur_c is already present in the neighboring connections of `selectedNeighbors[idx]` then no need to modify any connections or run the heuristics.
                if (!is_cur_c_present) {
                    if (sz_link_list_other < Mcurmax) {
                        data[sz_link_list_other] = cur_c;
                        setListCount(ll_other, sz_link_list_other + 1);
                    } else {
                        // finding the "weakest" element to replace it with the new one
                        dist_t d_max = fstdistfunc_(getDataByInternalId(cur_c), getDataByInternalId(selectedNeighbors[idx]),
                                                    dist_func_param_);
                        // Heuristic:
                        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                        candidates.emplace(d_max, cur_c);

                        for (size_t j = 0; j < sz_link_list_other; j++) {
                            candidates.emplace(
                                    fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(selectedNeighbors[idx]),
                                                 dist_func_param_), data[j]);
                        }

                        getNeighborsNearest(candidates, Mcurmax);

                        int indx = 0;
                        while (candidates.size() > 0) {
                            data[indx] = candidates.top().second;
                            candidates.pop();
                            indx++;
                        }

                        setListCount(ll_other, indx);
                        // Nearest K:
                        /*int indx = -1;
                        for (int j = 0; j < sz_link_list_other; j++) {
                            dist_t d = fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(rez[idx]), dist_func_param_);
                            if (d > d_max) {
                                indx = j;
                                d_max = d;
                            }
                        }
                        if (indx >= 0) {
                            data[indx] = cur_c;
                        } */
                    }
                }
            }

            return next_closest_entry_point;
        }

        std::mutex global;
        size_t ef_;

        void setEf(size_t ef) {
            ef_ = ef;
        }


        std::priority_queue<std::pair<dist_t, tableint>> searchKnnInternal(void *query_data, int k) {
            std::priority_queue<std::pair<dist_t, tableint  >> top_candidates;
            if (cur_element_count == 0) return top_candidates;
            tableint currObj = enterpoint_node_;
            dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(enterpoint_node_), dist_func_param_);

            for (size_t level = maxlevel_; level > 0; level--) {
                bool changed = true;
                while (changed) {
                    changed = false;
                    int *data;
                    data = (int *) get_linklist(currObj,level);
                    int size = getListCount(data);
                    tableint *datal = (tableint *) (data + 1);
                    for (int i = 0; i < size; i++) {
                        tableint cand = datal[i];
                        if (cand < 0 || cand > max_elements_)
                            throw std::runtime_error("cand error");
                        dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand), dist_func_param_);

                        if (d < curdist) {
                            curdist = d;
                            currObj = cand;
                            changed = true;
                        }
                    }
                }
            }

            if (num_deleted_) {
                std::priority_queue<std::pair<dist_t, tableint  >> top_candidates1=searchBaseLayerST<true>(currObj, query_data,
                                                                                                           ef_);
                top_candidates.swap(top_candidates1);
            }
            else{
                std::priority_queue<std::pair<dist_t, tableint  >> top_candidates1=searchBaseLayerST<false>(currObj, query_data,
                                                                                                            ef_);
                top_candidates.swap(top_candidates1);
            }

            while (top_candidates.size() > k) {
                top_candidates.pop();
            }
            return top_candidates;
        };

        void resizeIndex(size_t new_max_elements){
            if (new_max_elements<cur_element_count)
                throw std::runtime_error("Cannot resize, max element is less than the current number of elements");


            delete visited_list_pool_;
            visited_list_pool_ = new VisitedListPool(1, new_max_elements);


            element_levels_.resize(new_max_elements);

            std::vector<std::mutex>(new_max_elements).swap(link_list_locks_);

            // Reallocate base layer
            char * data_level0_memory_new = (char *) realloc(data_level0_memory_, new_max_elements * size_data_per_element_);
            if (data_level0_memory_new == nullptr)
                throw std::runtime_error("Not enough memory: resizeIndex failed to allocate base layer");
            data_level0_memory_ = data_level0_memory_new;

            // Reallocate all other layers
            char ** linkLists_new = (char **) realloc(linkLists_, sizeof(void *) * new_max_elements);
            if (linkLists_new == nullptr)
                throw std::runtime_error("Not enough memory: resizeIndex failed to allocate other layers");
            linkLists_ = linkLists_new;

            max_elements_ = new_max_elements;
        }

        void saveIndex(const std::string &location) {
            std::ofstream output(location, std::ios::binary);
            std::streampos position;

            writeBinaryPOD(output, offsetLevel0_);
            writeBinaryPOD(output, max_elements_);
            writeBinaryPOD(output, cur_element_count);
            writeBinaryPOD(output, size_data_per_element_);
            writeBinaryPOD(output, label_offset_);
            writeBinaryPOD(output, offsetData_);
            writeBinaryPOD(output, maxlevel_);
            writeBinaryPOD(output, enterpoint_node_);
            writeBinaryPOD(output, maxM_);

            writeBinaryPOD(output, maxM0_);
            writeBinaryPOD(output, M_);
            writeBinaryPOD(output, mult_);
            writeBinaryPOD(output, ef_construction_);

            output.write(data_level0_memory_, cur_element_count * size_data_per_element_);

            for (size_t i = 0; i < cur_element_count; i++) {
                unsigned int linkListSize = element_levels_[i] > 0 ? size_links_per_element_ * element_levels_[i] : 0;
                writeBinaryPOD(output, linkListSize);
                if (linkListSize)
                    output.write(linkLists_[i], linkListSize);
            }
            output.close();
        }

        void loadIndex(const std::string &location, SpaceInterface<dist_t> *s, size_t max_elements_i=0) {
            std::ifstream input(location, std::ios::binary);

            if (!input.is_open())
                throw std::runtime_error("Cannot open file");

            // get file size:
            input.seekg(0,input.end);
            std::streampos total_filesize=input.tellg();
            input.seekg(0,input.beg);

            readBinaryPOD(input, offsetLevel0_);
            readBinaryPOD(input, max_elements_);
            readBinaryPOD(input, cur_element_count);

            size_t max_elements = max_elements_i;
            if(max_elements < cur_element_count)
                max_elements = max_elements_;
            max_elements_ = max_elements;
            readBinaryPOD(input, size_data_per_element_);
            readBinaryPOD(input, label_offset_);
            readBinaryPOD(input, offsetData_);
            readBinaryPOD(input, maxlevel_);
            readBinaryPOD(input, enterpoint_node_);

            readBinaryPOD(input, maxM_);
            readBinaryPOD(input, maxM0_);
            readBinaryPOD(input, M_);
            readBinaryPOD(input, mult_);
            readBinaryPOD(input, ef_construction_);


            data_size_ = s->get_data_size();
            fstdistfunc_ = s->get_dist_func();
            dist_func_param_ = s->get_dist_func_param();

            auto pos=input.tellg();


            /// Optional - check if index is ok:

            // input.seekg(cur_element_count * size_data_per_element_,input.cur);
            // for (size_t i = 0; i < cur_element_count; i++) {
            //     if(input.tellg() < 0 || input.tellg()>=total_filesize){
            //         throw std::runtime_error("Index seems to be corrupted or unsupported");
            //     }

            //     unsigned int linkListSize;
            //     readBinaryPOD(input, linkListSize);
            //     if (linkListSize != 0) {
            //         input.seekg(linkListSize,input.cur);
            //     }
            // }

            // // throw exception if it either corrupted or old index
            // if(input.tellg()!=total_filesize)
            //     throw std::runtime_error("Index seems to be corrupted or unsupported");

            // input.clear();

            /// Optional check end

            input.seekg(pos,input.beg);

            data_level0_memory_ = (char *) malloc(max_elements * size_data_per_element_);
            if (data_level0_memory_ == nullptr)
                throw std::runtime_error("Not enough memory: loadIndex failed to allocate level0");
            input.read(data_level0_memory_, cur_element_count * size_data_per_element_);

            size_links_per_element_ = maxM_ * sizeof(tableint) + sizeof(linklistsizeint);

            size_links_level0_ = maxM0_ * sizeof(tableint) + sizeof(linklistsizeint);
            std::vector<std::mutex>(max_elements).swap(link_list_locks_);
            std::vector<std::mutex>(max_update_element_locks).swap(link_list_update_locks_);

            visited_list_pool_ = new VisitedListPool(1, max_elements);

            linkLists_ = (char **) malloc(sizeof(void *) * max_elements);
            if (linkLists_ == nullptr)
                throw std::runtime_error("Not enough memory: loadIndex failed to allocate linklists");
            element_levels_ = std::vector<int>(max_elements);
            revSize_ = 1.0 / mult_;
            ef_ = 10;
            for (size_t i = 0; i < cur_element_count; i++) {
                label_lookup_[getExternalLabel(i)]=i;
                unsigned int linkListSize;
                readBinaryPOD(input, linkListSize);
                if (linkListSize == 0) {
                    element_levels_[i] = 0;

                    linkLists_[i] = nullptr;
                } else {
                    element_levels_[i] = linkListSize / size_links_per_element_;
                    linkLists_[i] = (char *) malloc(linkListSize);
                    if (linkLists_[i] == nullptr)
                        throw std::runtime_error("Not enough memory: loadIndex failed to allocate linklist");
                    input.read(linkLists_[i], linkListSize);
                }
            }

            for (size_t i = 0; i < cur_element_count; i++) {
                if(isMarkedDeleted(i))
                    num_deleted_ += 1;
            }

            input.close();

            return;
        }

        template<typename data_t>
        std::vector<data_t> getDataByLabel(labeltype label) const
        {
            tableint label_c;
            auto search = label_lookup_.find(label);
            if (search == label_lookup_.end() || isMarkedDeleted(search->second)) {
                throw std::runtime_error("Label not found");
            }
            label_c = search->second;

            char* data_ptrv = getDataByInternalId(label_c);
            size_t dim = *((size_t *) dist_func_param_);
            std::vector<data_t> data;
            data_t* data_ptr = (data_t*) data_ptrv;
            for (int i = 0; i < dim; i++) {
                data.push_back(*data_ptr);
                data_ptr += 1;
            }
            return data;
        }

        static const unsigned char DELETE_MARK = 0x01;
        // static const unsigned char REUSE_MARK = 0x10;
        /**
         * Marks an element with the given label deleted, does NOT really change the current graph.
         * @param label
         */
        void markDelete(labeltype label)
        {
            auto search = label_lookup_.find(label);
            if (search == label_lookup_.end()) {
                throw std::runtime_error("Label not found");
            }
            tableint internalId = search->second;
            markDeletedInternal(internalId);
        }

        /**
         * Uses the first 8 bits of the memory for the linked list to store the mark,
         * whereas maxM0_ has to be limited to the lower 24 bits, however, still large enough in almost all cases.
         * @param internalId
         */
        void markDeletedInternal(tableint internalId) {
            assert(internalId < cur_element_count);
            if (!isMarkedDeleted(internalId))
            {
                unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId))+2;
                *ll_cur |= DELETE_MARK;
                num_deleted_ += 1;
            }
            else
            {
                throw std::runtime_error("The requested to delete element is already deleted");
            }
        }

        /**
         * Remove the deleted mark of the node, does NOT really change the current graph.
         * @param label
         */
        void unmarkDelete(labeltype label)
        {
            auto search = label_lookup_.find(label);
            if (search == label_lookup_.end()) {
                throw std::runtime_error("Label not found");
            }
            tableint internalId = search->second;
            unmarkDeletedInternal(internalId);
        }

        /**
         * Remove the deleted mark of the node.
         * @param internalId
         */
        void unmarkDeletedInternal(tableint internalId) {
            assert(internalId < cur_element_count);
            if (isMarkedDeleted(internalId))
            {
                unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId))+2;
                *ll_cur &= ~DELETE_MARK;
                num_deleted_ -= 1;
            }
            else
            {
                throw std::runtime_error("The requested to undelete element is not deleted");
            }
        }

        /**
         * Checks the first 8 bits of the memory to see if the element is marked deleted.
         * @param internalId
         * @return
         */
        bool isMarkedDeleted(tableint internalId) const {
            unsigned char *ll_cur = ((unsigned char*)get_linklist0(internalId))+2;
            return *ll_cur & DELETE_MARK;
        }

        unsigned short int getListCount(linklistsizeint * ptr) const {
            return *((unsigned short int *)ptr);
        }

        void setListCount(linklistsizeint * ptr, unsigned short int size) const {
            *((unsigned short int*)(ptr))=*((unsigned short int *)&size);
        }

        void addPoint(const void *data_point, labeltype label) {
            addPoint(data_point, label,-1);
        }

        void updatePoint(const void *dataPoint, tableint internalId, float updateNeighborProbability) {
            // update the feature vector associated with existing point with new vector
            memcpy(getDataByInternalId(internalId), dataPoint, data_size_);

            int maxLevelCopy = maxlevel_;
            tableint entryPointCopy = enterpoint_node_;
            // If point to be updated is entry point and graph just contains single element then just return.
            if (entryPointCopy == internalId && cur_element_count == 1)
                return;

            int elemLevel = element_levels_[internalId];
            std::uniform_real_distribution<float> distribution(0.0, 1.0);
            for (int layer = 0; layer <= elemLevel; layer++) {
                std::unordered_set<tableint> sCand;
                std::unordered_set<tableint> sNeigh;
                std::vector<tableint> listOneHop = getConnectionsWithLock(internalId, layer);
                if (listOneHop.size() == 0)
                    continue;

                sCand.insert(internalId);

                for (auto&& elOneHop : listOneHop) {
                    sCand.insert(elOneHop);

                    if (distribution(update_probability_generator_) > updateNeighborProbability)
                        continue;

                    sNeigh.insert(elOneHop);

                    std::vector<tableint> listTwoHop = getConnectionsWithLock(elOneHop, layer);
                    for (auto&& elTwoHop : listTwoHop) {
                        sCand.insert(elTwoHop);
                    }
                }

                for (auto&& neigh : sNeigh) {
                    // if (neigh == internalId)
                    //     continue;

                    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                    size_t size = sCand.find(neigh) == sCand.end() ? sCand.size() : sCand.size() - 1; // sCand guaranteed to have size >= 1
                    size_t elementsToKeep = std::min(ef_construction_, size);
                    for (auto&& cand : sCand) {
                        if (cand == neigh)
                            continue;

                        dist_t distance = fstdistfunc_(getDataByInternalId(neigh), getDataByInternalId(cand), dist_func_param_);
                        if (candidates.size() < elementsToKeep) {
                            candidates.emplace(distance, cand);
                        } else {
                            if (distance < candidates.top().first) {
                                candidates.pop();
                                candidates.emplace(distance, cand);
                            }
                        }
                    }

                    // Retrieve neighbours using heuristic and set connections.
                    getNeighborsByHeuristic2(candidates, layer == 0 ? maxM0_ : maxM_);

                    {
                        std::unique_lock <std::mutex> lock(link_list_locks_[neigh]);
                        linklistsizeint *ll_cur;
                        ll_cur = get_linklist_at_level(neigh, layer);
                        size_t candSize = candidates.size();
                        setListCount(ll_cur, candSize);
                        tableint *data = (tableint *) (ll_cur + 1);
                        for (size_t idx = 0; idx < candSize; idx++) {
                            data[idx] = candidates.top().second;
                            candidates.pop();
                        }
                    }
                }
            }

            repairConnectionsForUpdate(dataPoint, entryPointCopy, internalId, elemLevel, maxLevelCopy);
        };

        void repairConnectionsForUpdate(const void *dataPoint, tableint entryPointInternalId, tableint dataPointInternalId, int dataPointLevel, int maxLevel) {
            tableint currObj = entryPointInternalId;
            if (dataPointLevel < maxLevel) {
                dist_t curdist = fstdistfunc_(dataPoint, getDataByInternalId(currObj), dist_func_param_);
                for (int level = maxLevel; level > dataPointLevel; level--) {
                    bool changed = true;
                    while (changed) {
                        changed = false;
                        unsigned int *data;
                        std::unique_lock <std::mutex> lock(link_list_locks_[currObj]);
                        data = get_linklist_at_level(currObj,level);
                        int size = getListCount(data);
                        tableint *datal = (tableint *) (data + 1);
#ifdef USE_SSE
                        _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
#endif
                        for (int i = 0; i < size; i++) {
#ifdef USE_SSE
                            _mm_prefetch(getDataByInternalId(*(datal + i + 1)), _MM_HINT_T0);
#endif
                            tableint cand = datal[i];
                            dist_t d = fstdistfunc_(dataPoint, getDataByInternalId(cand), dist_func_param_);
                            if (d < curdist) {
                                curdist = d;
                                currObj = cand;
                                changed = true;
                            }
                        }
                    }
                }
            }

            if (dataPointLevel > maxLevel)
                throw std::runtime_error("Level of item to be updated cannot be bigger than max level");

            for (int level = dataPointLevel; level >= 0; level--) {
                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> topCandidates = searchBaseLayer(
                        currObj, dataPoint, level);

                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> filteredTopCandidates;
                while (topCandidates.size() > 0) {
                    if (topCandidates.top().second != dataPointInternalId)
                        filteredTopCandidates.push(topCandidates.top());

                    topCandidates.pop();
                }

                // Since element_levels_ is being used to get `dataPointLevel`, there could be cases where `topCandidates` could just contains entry point itself.
                // To prevent self loops, the `topCandidates` is filtered and thus can be empty.
                if (filteredTopCandidates.size() > 0) {
                    bool epDeleted = isMarkedDeleted(entryPointInternalId);
                    if (epDeleted) {
                        filteredTopCandidates.emplace(fstdistfunc_(dataPoint, getDataByInternalId(entryPointInternalId), dist_func_param_), entryPointInternalId);
                        if (filteredTopCandidates.size() > ef_construction_)
                            filteredTopCandidates.pop();
                    }

                    currObj = mutuallyConnectNewElement(dataPoint, dataPointInternalId, filteredTopCandidates, level, true);
                }
            }
        }

        std::vector<tableint> getConnectionsWithLock(tableint internalId, int level) {
            std::unique_lock <std::mutex> lock(link_list_locks_[internalId]);
            unsigned int *data = get_linklist_at_level(internalId, level);
            int size = getListCount(data);
            std::vector<tableint> result(size);
            tableint *ll = (tableint *) (data + 1);
            memcpy(result.data(), ll,size * sizeof(tableint));
            return result;
        };

        tableint addPoint(const void *data_point, labeltype label, int level) {

            tableint cur_c = 0;
            {
                // Checking if the element with the same label already exists
                // if so, updating it *instead* of creating a new element.
                std::unique_lock <std::mutex> templock_curr(cur_element_count_guard_);
                auto search = label_lookup_.find(label);
                if (search != label_lookup_.end()) {
                    tableint existingInternalId = search->second;
                    templock_curr.unlock();

                    std::unique_lock <std::mutex> lock_el_update(link_list_update_locks_[(existingInternalId & (max_update_element_locks - 1))]);

                    if (isMarkedDeleted(existingInternalId)) {
                        unmarkDeletedInternal(existingInternalId);
                    }
                    updatePoint(data_point, existingInternalId, 1.0);
                    
                    return existingInternalId;
                }

                if (cur_element_count >= max_elements_) {
                    throw std::runtime_error("The number of elements exceeds the specified limit");
                };

                cur_c = cur_element_count;
                cur_element_count++;
                label_lookup_[label] = cur_c;
            }

            // Take update lock to prevent race conditions on an element with insertion/update at the same time.
            std::unique_lock <std::mutex> lock_el_update(link_list_update_locks_[(cur_c & (max_update_element_locks - 1))]);
            std::unique_lock <std::mutex> lock_el(link_list_locks_[cur_c]);
            int curlevel = getRandomLevel(mult_);
            if (level > 0)
                curlevel = level;

            element_levels_[cur_c] = curlevel;


            std::unique_lock <std::mutex> templock(global);
            int maxlevelcopy = maxlevel_;
            if (curlevel <= maxlevelcopy)
                templock.unlock();
            tableint currObj = enterpoint_node_;
            tableint enterpoint_copy = enterpoint_node_;


            memset(data_level0_memory_ + cur_c * size_data_per_element_ + offsetLevel0_, 0, size_data_per_element_);

            // Initialisation of the dat and labela
            memcpy(getExternalLabeLp(cur_c), &label, sizeof(labeltype));
            memcpy(getDataByInternalId(cur_c), data_point, data_size_);


            if (curlevel) {
                linkLists_[cur_c] = (char *) malloc(size_links_per_element_ * curlevel + 1);
                if (linkLists_[cur_c] == nullptr)
                    throw std::runtime_error("Not enough memory: addPoint failed to allocate linklist");
                memset(linkLists_[cur_c], 0, size_links_per_element_ * curlevel + 1);
            }

            if ((signed)currObj != -1) { // not the first object

                if (curlevel < maxlevelcopy) {

                    dist_t curdist = fstdistfunc_(data_point, getDataByInternalId(currObj), dist_func_param_);
                    for (int level = maxlevelcopy; level > curlevel; level--) {


                        bool changed = true;
                        while (changed) {
                            changed = false;
                            unsigned int *data;
                            std::unique_lock <std::mutex> lock(link_list_locks_[currObj]);
                            data = get_linklist(currObj,level);
                            int size = getListCount(data);

                            tableint *datal = (tableint *) (data + 1);
                            for (int i = 0; i < size; i++) {
                                tableint cand = datal[i];
                                if (cand < 0 || cand > max_elements_)
                                    throw std::runtime_error("cand error");
                                dist_t d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                                if (d < curdist) {
                                    curdist = d;
                                    currObj = cand;
                                    changed = true;
                                }
                            }
                        }
                    }
                }

                bool epDeleted = isMarkedDeleted(enterpoint_copy);
                for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--) {
                    if (level > maxlevelcopy || level < 0)  // possible?
                        throw std::runtime_error("Level error");

                    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates = searchBaseLayer(
                            currObj, data_point, level);
                    if (epDeleted) {
                        top_candidates.emplace(fstdistfunc_(data_point, getDataByInternalId(enterpoint_copy), dist_func_param_), enterpoint_copy);
                        if (top_candidates.size() > ef_construction_)
                            top_candidates.pop();
                    }
                    currObj = mutuallyConnectNewElement(data_point, cur_c, top_candidates, level, false);
                }


            } else {
                // Do nothing for the first element
                enterpoint_node_ = 0;
                maxlevel_ = curlevel;

            }

            //Releasing lock for the maximum level
            if (curlevel > maxlevelcopy) {
                enterpoint_node_ = cur_c;
                maxlevel_ = curlevel;
            }
            return cur_c;
        };

        tableint addPointAlpha(const void *data_point, labeltype label, int level = -1) {

            tableint cur_c = 0;
            {
                // Checking if the element with the same label already exists
                // if so, updating it *instead* of creating a new element.
                std::unique_lock <std::mutex> templock_curr(cur_element_count_guard_);
                auto search = label_lookup_.find(label);
                if (search != label_lookup_.end()) {
                    tableint existingInternalId = search->second;
                    templock_curr.unlock();

                    std::unique_lock <std::mutex> lock_el_update(link_list_update_locks_[(existingInternalId & (max_update_element_locks - 1))]);

                    if (isMarkedDeleted(existingInternalId)) {
                        unmarkDeletedInternal(existingInternalId);
                    }
                    updatePoint(data_point, existingInternalId, 1.0);
                    
                    return existingInternalId;
                }

                if (cur_element_count >= max_elements_) {
                    throw std::runtime_error("The number of elements exceeds the specified limit");
                };

                cur_c = cur_element_count;
                cur_element_count++;
                label_lookup_[label] = cur_c;
            }

            // Take update lock to prevent race conditions on an element with insertion/update at the same time.
            std::unique_lock <std::mutex> lock_el_update(link_list_update_locks_[(cur_c & (max_update_element_locks - 1))]);
            std::unique_lock <std::mutex> lock_el(link_list_locks_[cur_c]);
            int curlevel = getRandomLevel(mult_);
            if (level > 0)
                curlevel = level;

            element_levels_[cur_c] = curlevel;


            std::unique_lock <std::mutex> templock(global);
            int maxlevelcopy = maxlevel_;
            if (curlevel <= maxlevelcopy)
                templock.unlock();
            tableint currObj = enterpoint_node_;
            tableint enterpoint_copy = enterpoint_node_;


            memset(data_level0_memory_ + cur_c * size_data_per_element_ + offsetLevel0_, 0, size_data_per_element_);

            // Initialisation of the dat and labela
            memcpy(getExternalLabeLp(cur_c), &label, sizeof(labeltype));
            memcpy(getDataByInternalId(cur_c), data_point, data_size_);


            if (curlevel) {
                linkLists_[cur_c] = (char *) malloc(size_links_per_element_ * curlevel + 1);
                if (linkLists_[cur_c] == nullptr)
                    throw std::runtime_error("Not enough memory: addPoint failed to allocate linklist");
                memset(linkLists_[cur_c], 0, size_links_per_element_ * curlevel + 1);
            }

            if ((signed)currObj != -1) { // not the first object

                if (curlevel < maxlevelcopy) {

                    dist_t curdist = fstdistfunc_(data_point, getDataByInternalId(currObj), dist_func_param_);
                    for (int level = maxlevelcopy; level > curlevel; level--) {


                        bool changed = true;
                        while (changed) {
                            changed = false;
                            unsigned int *data;
                            std::unique_lock <std::mutex> lock(link_list_locks_[currObj]);
                            data = get_linklist(currObj,level);
                            int size = getListCount(data);

                            tableint *datal = (tableint *) (data + 1);
                            for (int i = 0; i < size; i++) {
                                tableint cand = datal[i];
                                if (cand < 0 || cand > max_elements_)
                                    throw std::runtime_error("cand error");
                                dist_t d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                                if (d < curdist) {
                                    curdist = d;
                                    currObj = cand;
                                    changed = true;
                                }
                            }
                        }
                    }
                }

                bool epDeleted = isMarkedDeleted(enterpoint_copy);
                for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--) {
                    if (level > maxlevelcopy || level < 0)  // possible?
                        throw std::runtime_error("Level error");

                    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates = searchBaseLayer(
                            currObj, data_point, level);
                    if (epDeleted) {
                        top_candidates.emplace(fstdistfunc_(data_point, getDataByInternalId(enterpoint_copy), dist_func_param_), enterpoint_copy);
                        if (top_candidates.size() > ef_construction_)
                            top_candidates.pop();
                    }
                    currObj = mutuallyConnectNewElementAlpha(data_point, cur_c, top_candidates, level, false);
                }


            } else {
                // Do nothing for the first element
                enterpoint_node_ = 0;
                maxlevel_ = curlevel;

            }

            //Releasing lock for the maximum level
            if (curlevel > maxlevelcopy) {
                enterpoint_node_ = cur_c;
                maxlevel_ = curlevel;
            }
            return cur_c;
        };


        tableint addPointPlain(const void *data_point, labeltype label, int level = -1) {

            tableint cur_c = 0;
            {
                // Checking if the element with the same label already exists
                // if so, updating it *instead* of creating a new element.
                std::unique_lock <std::mutex> templock_curr(cur_element_count_guard_);
                auto search = label_lookup_.find(label);
                if (search != label_lookup_.end()) {
                    tableint existingInternalId = search->second;
                    templock_curr.unlock();

                    std::unique_lock <std::mutex> lock_el_update(link_list_update_locks_[(existingInternalId & (max_update_element_locks - 1))]);

                    if (isMarkedDeleted(existingInternalId)) {
                        unmarkDeletedInternal(existingInternalId);
                    }
                    updatePoint(data_point, existingInternalId, 1.0);
                    
                    return existingInternalId;
                }

                if (cur_element_count >= max_elements_) {
                    throw std::runtime_error("The number of elements exceeds the specified limit");
                };

                cur_c = cur_element_count;
                cur_element_count++;
                label_lookup_[label] = cur_c;
            }

            // Take update lock to prevent race conditions on an element with insertion/update at the same time.
            std::unique_lock <std::mutex> lock_el_update(link_list_update_locks_[(cur_c & (max_update_element_locks - 1))]);
            std::unique_lock <std::mutex> lock_el(link_list_locks_[cur_c]);
            // int curlevel = getRandomLevel(mult_);
            int curlevel = 0;
            if (level > 0)
                curlevel = level;

            element_levels_[cur_c] = curlevel;


            std::unique_lock <std::mutex> templock(global);
            int maxlevelcopy = maxlevel_;
            if (curlevel <= maxlevelcopy)
                templock.unlock();
            tableint currObj = enterpoint_node_;
            tableint enterpoint_copy = enterpoint_node_;


            memset(data_level0_memory_ + cur_c * size_data_per_element_ + offsetLevel0_, 0, size_data_per_element_);

            // Initialisation of the dat and labela
            memcpy(getExternalLabeLp(cur_c), &label, sizeof(labeltype));
            memcpy(getDataByInternalId(cur_c), data_point, data_size_);
            // if(cur_c != label){
            //     std::cout << cur_c << " ," << label << std::endl;
            // }


            if (curlevel) {
                linkLists_[cur_c] = (char *) malloc(size_links_per_element_ * curlevel + 1);
                if (linkLists_[cur_c] == nullptr)
                    throw std::runtime_error("Not enough memory: addPoint failed to allocate linklist");
                memset(linkLists_[cur_c], 0, size_links_per_element_ * curlevel + 1);
            }

            if ((signed)currObj != -1) { // not the first object

                if (curlevel < maxlevelcopy) {

                    dist_t curdist = fstdistfunc_(data_point, getDataByInternalId(currObj), dist_func_param_);
                    for (int level = maxlevelcopy; level > curlevel; level--) {


                        bool changed = true;
                        while (changed) {
                            changed = false;
                            unsigned int *data;
                            std::unique_lock <std::mutex> lock(link_list_locks_[currObj]);
                            data = get_linklist(currObj,level);
                            int size = getListCount(data);

                            tableint *datal = (tableint *) (data + 1);
                            for (int i = 0; i < size; i++) {
                                tableint cand = datal[i];
                                if (cand < 0 || cand > max_elements_)
                                    throw std::runtime_error("cand error");
                                dist_t d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                                if (d < curdist) {
                                    curdist = d;
                                    currObj = cand;
                                    changed = true;
                                }
                            }
                        }
                    }
                }

                bool epDeleted = isMarkedDeleted(enterpoint_copy);
                for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--) {
                    if (level > maxlevelcopy || level < 0)  // possible?
                        throw std::runtime_error("Level error");

                    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates = searchBaseLayer(
                            currObj, data_point, level);
                    if (epDeleted) {
                        top_candidates.emplace(fstdistfunc_(data_point, getDataByInternalId(enterpoint_copy), dist_func_param_), enterpoint_copy);
                        if (top_candidates.size() > ef_construction_)
                            top_candidates.pop();
                    }
                    currObj = mutuallyConnectNewElement(data_point, cur_c, top_candidates, level, false);
                }


            } else {
                // Do nothing for the first element
                enterpoint_node_ = 0;
                maxlevel_ = curlevel;

            }

            //Releasing lock for the maximum level
            if (curlevel > maxlevelcopy) {
                enterpoint_node_ = cur_c;
                maxlevel_ = curlevel;
            }
            return cur_c;
        };

        tableint addPointPlain_with_id(const void *data_point, labeltype label, int internal_id) {

            tableint cur_c = internal_id;
            {
                // Checking if the element with the same label already exists
                // if so, updating it *instead* of creating a new element.
                std::unique_lock <std::mutex> templock_curr(cur_element_count_guard_);
                if (cur_element_count >= max_elements_) {
                    throw std::runtime_error("The number of elements exceeds the specified limit");
                };

                cur_element_count++;
                label_lookup_[label] = cur_c;
            }

            // Take update lock to prevent race conditions on an element with insertion/update at the same time.
            std::unique_lock <std::mutex> lock_el_update(link_list_update_locks_[(cur_c & (max_update_element_locks - 1))]);
            std::unique_lock <std::mutex> lock_el(link_list_locks_[cur_c]);
            // int curlevel = getRandomLevel(mult_);
            int curlevel = 0;

            element_levels_[cur_c] = curlevel;


            std::unique_lock <std::mutex> templock(global);
            int maxlevelcopy = maxlevel_;
            if (curlevel <= maxlevelcopy)
                templock.unlock();
            tableint currObj = enterpoint_node_;
            tableint enterpoint_copy = enterpoint_node_;
            // tableint currObj = rand() % (cur_element_count - 1);
            // tableint enterpoint_copy = currObj;


            memset(data_level0_memory_ + cur_c * size_data_per_element_ + offsetLevel0_, 0, size_data_per_element_);

            // Initialisation of the dat and labela
            memcpy(getExternalLabeLp(cur_c), &label, sizeof(labeltype));
            memcpy(getDataByInternalId(cur_c), data_point, data_size_);
            // if(cur_c != label){
            //     std::cout << cur_c << " ," << label << std::endl;
            // }


            if ((signed)currObj != -1) { // not the first object

                if (curlevel < maxlevelcopy) {

                    dist_t curdist = fstdistfunc_(data_point, getDataByInternalId(currObj), dist_func_param_);
                    for (int level = maxlevelcopy; level > curlevel; level--) {


                        bool changed = true;
                        while (changed) {
                            changed = false;
                            unsigned int *data;
                            std::unique_lock <std::mutex> lock(link_list_locks_[currObj]);
                            data = get_linklist(currObj,level);
                            int size = getListCount(data);

                            tableint *datal = (tableint *) (data + 1);
                            for (int i = 0; i < size; i++) {
                                tableint cand = datal[i];
                                if (cand < 0 || cand > max_elements_)
                                    throw std::runtime_error("cand error");
                                dist_t d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                                if (d < curdist) {
                                    curdist = d;
                                    currObj = cand;
                                    changed = true;
                                }
                            }
                        }
                    }
                }

                bool epDeleted = isMarkedDeleted(enterpoint_copy);
                for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--) {
                    if (level > maxlevelcopy || level < 0)  // possible?
                        throw std::runtime_error("Level error");

                    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates = searchBaseLayer(
                            currObj, data_point, level);
                    if (epDeleted) {
                        top_candidates.emplace(fstdistfunc_(data_point, getDataByInternalId(enterpoint_copy), dist_func_param_), enterpoint_copy);
                        if (top_candidates.size() > ef_construction_)
                            top_candidates.pop();
                    }
                    currObj = mutuallyConnectNewElement(data_point, cur_c, top_candidates, level, false);
                }


            } else {
                // Do nothing for the first element
                enterpoint_node_ = 0;
                maxlevel_ = curlevel;

            }

            //Releasing lock for the maximum level
            if (curlevel > maxlevelcopy) {
                enterpoint_node_ = cur_c;
                maxlevel_ = curlevel;
            }
            return cur_c;
        };


        tableint addPointRandom(const void *data_point, labeltype label, int level = -1) {

            tableint cur_c = 0;
            {
                // Checking if the element with the same label already exists
                // if so, updating it *instead* of creating a new element.
                std::unique_lock <std::mutex> templock_curr(cur_element_count_guard_);
                auto search = label_lookup_.find(label);
                if (search != label_lookup_.end()) {
                    tableint existingInternalId = search->second;
                    templock_curr.unlock();

                    std::unique_lock <std::mutex> lock_el_update(link_list_update_locks_[(existingInternalId & (max_update_element_locks - 1))]);

                    if (isMarkedDeleted(existingInternalId)) {
                        unmarkDeletedInternal(existingInternalId);
                    }
                    updatePoint(data_point, existingInternalId, 1.0);
                    
                    return existingInternalId;
                }

                if (cur_element_count >= max_elements_) {
                    throw std::runtime_error("The number of elements exceeds the specified limit");
                };

                cur_c = cur_element_count;
                cur_element_count++;
                label_lookup_[label] = cur_c;
            }

            // Take update lock to prevent race conditions on an element with insertion/update at the same time.
            std::unique_lock <std::mutex> lock_el_update(link_list_update_locks_[(cur_c & (max_update_element_locks - 1))]);
            std::unique_lock <std::mutex> lock_el(link_list_locks_[cur_c]);
            int curlevel = getRandomLevel(mult_);
            if (level > 0)
                curlevel = level;

            element_levels_[cur_c] = curlevel;


            std::unique_lock <std::mutex> templock(global);
            int maxlevelcopy = maxlevel_;
            if (curlevel <= maxlevelcopy)
                templock.unlock();
            tableint currObj = enterpoint_node_;
            tableint enterpoint_copy = enterpoint_node_;


            memset(data_level0_memory_ + cur_c * size_data_per_element_ + offsetLevel0_, 0, size_data_per_element_);

            // Initialisation of the dat and labela
            memcpy(getExternalLabeLp(cur_c), &label, sizeof(labeltype));
            memcpy(getDataByInternalId(cur_c), data_point, data_size_);


            if (curlevel) {
                linkLists_[cur_c] = (char *) malloc(size_links_per_element_ * curlevel + 1);
                if (linkLists_[cur_c] == nullptr)
                    throw std::runtime_error("Not enough memory: addPoint failed to allocate linklist");
                memset(linkLists_[cur_c], 0, size_links_per_element_ * curlevel + 1);
            }

            if ((signed)currObj != -1) { // not the first object

                if (curlevel < maxlevelcopy) {

                    dist_t curdist = fstdistfunc_(data_point, getDataByInternalId(currObj), dist_func_param_);
                    for (int level = maxlevelcopy; level > curlevel; level--) {


                        bool changed = true;
                        while (changed) {
                            changed = false;
                            unsigned int *data;
                            std::unique_lock <std::mutex> lock(link_list_locks_[currObj]);
                            data = get_linklist(currObj,level);
                            int size = getListCount(data);

                            tableint *datal = (tableint *) (data + 1);
                            for (int i = 0; i < size; i++) {
                                tableint cand = datal[i];
                                if (cand < 0 || cand > max_elements_)
                                    throw std::runtime_error("cand error");
                                dist_t d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                                if (d < curdist) {
                                    curdist = d;
                                    currObj = cand;
                                    changed = true;
                                }
                            }
                        }
                    }
                }

                bool epDeleted = isMarkedDeleted(enterpoint_copy);
                for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--) {
                    if (level > maxlevelcopy || level < 0)  // possible?
                        throw std::runtime_error("Level error");

                    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates = searchBaseLayer(
                            currObj, data_point, level);
                    if (epDeleted) {
                        top_candidates.emplace(fstdistfunc_(data_point, getDataByInternalId(enterpoint_copy), dist_func_param_), enterpoint_copy);
                        if (top_candidates.size() > ef_construction_)
                            top_candidates.pop();
                    }
                    currObj = mutuallyConnectNewElementRandom(data_point, cur_c, top_candidates, level, false);
                }


            } else {
                // Do nothing for the first element
                enterpoint_node_ = 0;
                maxlevel_ = curlevel;

            }

            //Releasing lock for the maximum level
            if (curlevel > maxlevelcopy) {
                enterpoint_node_ = cur_c;
                maxlevel_ = curlevel;
            }
            return cur_c;
        };

        tableint addPointNearest(const void *data_point, labeltype label, int level = -1) {

            tableint cur_c = 0;
            {
                // Checking if the element with the same label already exists
                // if so, updating it *instead* of creating a new element.
                std::unique_lock <std::mutex> templock_curr(cur_element_count_guard_);
                auto search = label_lookup_.find(label);
                if (search != label_lookup_.end()) {
                    tableint existingInternalId = search->second;
                    templock_curr.unlock();

                    std::unique_lock <std::mutex> lock_el_update(link_list_update_locks_[(existingInternalId & (max_update_element_locks - 1))]);

                    if (isMarkedDeleted(existingInternalId)) {
                        unmarkDeletedInternal(existingInternalId);
                    }
                    updatePoint(data_point, existingInternalId, 1.0);
                    
                    return existingInternalId;
                }

                if (cur_element_count >= max_elements_) {
                    throw std::runtime_error("The number of elements exceeds the specified limit");
                };

                cur_c = cur_element_count;
                cur_element_count++;
                label_lookup_[label] = cur_c;
            }

            // Take update lock to prevent race conditions on an element with insertion/update at the same time.
            std::unique_lock <std::mutex> lock_el_update(link_list_update_locks_[(cur_c & (max_update_element_locks - 1))]);
            std::unique_lock <std::mutex> lock_el(link_list_locks_[cur_c]);
            int curlevel = getRandomLevel(mult_);
            if (level > 0)
                curlevel = level;

            element_levels_[cur_c] = curlevel;


            std::unique_lock <std::mutex> templock(global);
            int maxlevelcopy = maxlevel_;
            if (curlevel <= maxlevelcopy)
                templock.unlock();
            tableint currObj = enterpoint_node_;
            tableint enterpoint_copy = enterpoint_node_;


            memset(data_level0_memory_ + cur_c * size_data_per_element_ + offsetLevel0_, 0, size_data_per_element_);

            // Initialisation of the dat and labela
            memcpy(getExternalLabeLp(cur_c), &label, sizeof(labeltype));
            memcpy(getDataByInternalId(cur_c), data_point, data_size_);


            if (curlevel) {
                linkLists_[cur_c] = (char *) malloc(size_links_per_element_ * curlevel + 1);
                if (linkLists_[cur_c] == nullptr)
                    throw std::runtime_error("Not enough memory: addPoint failed to allocate linklist");
                memset(linkLists_[cur_c], 0, size_links_per_element_ * curlevel + 1);
            }

            if ((signed)currObj != -1) { // not the first object

                if (curlevel < maxlevelcopy) {

                    dist_t curdist = fstdistfunc_(data_point, getDataByInternalId(currObj), dist_func_param_);
                    for (int level = maxlevelcopy; level > curlevel; level--) {


                        bool changed = true;
                        while (changed) {
                            changed = false;
                            unsigned int *data;
                            std::unique_lock <std::mutex> lock(link_list_locks_[currObj]);
                            data = get_linklist(currObj,level);
                            int size = getListCount(data);

                            tableint *datal = (tableint *) (data + 1);
                            for (int i = 0; i < size; i++) {
                                tableint cand = datal[i];
                                if (cand < 0 || cand > max_elements_)
                                    throw std::runtime_error("cand error");
                                dist_t d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                                if (d < curdist) {
                                    curdist = d;
                                    currObj = cand;
                                    changed = true;
                                }
                            }
                        }
                    }
                }

                bool epDeleted = isMarkedDeleted(enterpoint_copy);
                for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--) {
                    if (level > maxlevelcopy || level < 0)  // possible?
                        throw std::runtime_error("Level error");

                    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates = searchBaseLayer(
                            currObj, data_point, level);
                    if (epDeleted) {
                        top_candidates.emplace(fstdistfunc_(data_point, getDataByInternalId(enterpoint_copy), dist_func_param_), enterpoint_copy);
                        if (top_candidates.size() > ef_construction_)
                            top_candidates.pop();
                    }
                    currObj = mutuallyConnectNewElementNearest(data_point, cur_c, top_candidates, level, false);
                }


            } else {
                // Do nothing for the first element
                enterpoint_node_ = 0;
                maxlevel_ = curlevel;

            }

            //Releasing lock for the maximum level
            if (curlevel > maxlevelcopy) {
                enterpoint_node_ = cur_c;
                maxlevel_ = curlevel;
            }
            return cur_c;
        };

        //max heap
        std::priority_queue<std::pair<dist_t, labeltype >>
        searchKnn(void *query_data, size_t k, int adaptive=0) const {
            
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            if (cur_element_count == 0) return result;

            tableint currObj = enterpoint_node_;
#ifdef COUNT_DIST_TIME
            StopW stopw = StopW();
#endif
#ifndef ED2IP
            dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(enterpoint_node_), dist_func_param_);
#else
            dist_t curdist = hnswlib::L2Sqr_by_IP(query_data, getDataByInternalId(enterpoint_node_), getExternalLabel(enterpoint_node_), dist_func_param_);
#endif
#ifdef COUNT_DIST_TIME
            adsampling::distance_time += stopw.getElapsedTimeMicro();
#endif
            adsampling::tot_dist_calculation ++;
            adsampling::tot_full_dist++;
            for (int level = maxlevel_; level > 0; level--) {
                
                bool changed = true;
                while (changed) {
                    
                    changed = false;
                    unsigned int *data;

                    data = (unsigned int *) get_linklist(currObj, level);
                    int size = getListCount(data);
                    metric_hops++;
                    metric_distance_computations+=size;
                    adsampling::tot_hops++;
                    tableint *datal = (tableint *) (data + 1);
                    for (int i = 0; i < size; i++) {
                        tableint cand = datal[i];
                        if (cand < 0 || cand > max_elements_)
                            throw std::runtime_error("cand error");
                        adsampling::tot_dist_calculation ++;
                         {
#ifdef COUNT_DIST_TIME
                            StopW stopw = StopW();
#endif
#ifndef ED2IP
            dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand), dist_func_param_);
#else
            dist_t d = hnswlib::L2Sqr_by_IP(query_data, getDataByInternalId(cand), getExternalLabel(cand), dist_func_param_);
#endif
#ifdef COUNT_DIST_TIME
                            adsampling::distance_time += stopw.getElapsedTimeMicro();
#endif
#ifdef COUNT_DIMENSION
                            if (adaptive == 10)
                                adsampling::tot_dimension+= finger::D;
#endif
                            adsampling::tot_full_dist++;
                            if (d < curdist) {
                                curdist = d;
                                currObj = cand;
                                changed = true;
                            }
                        }
                    }
                }
            }
            
            //max heap
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            // std::cerr << currObj << ",";
            
            if (num_deleted_) {
                top_candidates=searchBaseLayerST<true,true>(currObj, query_data, std::max(ef_, k));
            }
            else{
                #ifndef DEEP_QUERY
                top_candidates=searchBaseLayerST<false,true>(currObj, query_data, std::max(ef_, k));
                #elif defined(STAT_QUERY)
                top_candidates=searchBaseLayerST_STAT_QUERY<false,true>(currObj, query_data, std::max(ef_, k), k);
                #else
                top_candidates=searchBaseLayerST<false,true>(currObj, query_data, std::max(ef_, k));
                while (top_candidates.size() > k) {
                    top_candidates.pop();
                }
                std::unordered_map<tableint, dist_t> gt;
                while (top_candidates.size() > 0) {
                    std::pair<dist_t, tableint> rez = top_candidates.top();
                    gt[rez.second] = rez.first;
                    top_candidates.pop();
                }
                top_candidates=searchBaseLayerST_DEEP_QUERY<false,true>(currObj, query_data, std::max(ef_, k), k, gt);
                #endif
            }

            //cerr << "search baselayer succeed!" << endl;
            while (top_candidates.size() > k) {
                top_candidates.pop();
            }
            while (top_candidates.size() > 0) {
                std::pair<dist_t, tableint> rez = top_candidates.top();
                result.push(std::pair<dist_t, labeltype>(rez.first, getExternalLabel(rez.second)));
                top_candidates.pop();
            }
            return result;
        };


                //plain
        std::priority_queue<std::pair<dist_t, labeltype >>
        searchKnnPlain(void *query_data, size_t k,  Metric* metric = nullptr, int ef = 0) const {
            size_t use_ef = ef >0 ? ef : ef_;
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            // unsigned entry_point = 0;
            // cout << entry_point << ":";

            // tableint currObj = entry_point;
            tableint currObj = enterpoint_node_;    

            //max heap
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            // std::cerr << currObj << ",";

            if(use_ef >= k) top_candidates=searchBaseLayerST<false,true>(currObj, query_data, std::max(use_ef, k), metric);
            else top_candidates=searchBaseLayernStep<false,true>(currObj, query_data, use_ef, k, metric);


            //cerr << "search baselayer succeed!" << endl;
            while (top_candidates.size() > k) {
                top_candidates.pop();
            }
            while (top_candidates.size() > 0) {
                std::pair<dist_t, tableint> rez = top_candidates.top();
                result.push(std::pair<dist_t, labeltype>(rez.first, getExternalLabel(rez.second)));
                top_candidates.pop();
            }
            return result;
        };

        // Trajectory-tracking version of searchKnnPlain
        std::priority_queue<std::pair<dist_t, labeltype >>
        searchKnnPlain_WithTrajectory(void *query_data, size_t k, std::vector<TrajectoryStep<dist_t>>* trajectory,
                                      Metric* metric = nullptr, int ef = 0) const {
            size_t use_ef = ef > 0 ? ef : ef_;
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            if (cur_element_count == 0) return result;

            unsigned entry_point = 0;
            tableint currObj = entry_point;

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;

            // Use trajectory-tracking search
            top_candidates = searchBaseLayerST_WithTrajectory<false, true>(currObj, query_data, std::max(use_ef, k), trajectory, metric);

            while (top_candidates.size() > k) {
                top_candidates.pop();
            }
            while (top_candidates.size() > 0) {
                std::pair<dist_t, tableint> rez = top_candidates.top();
                result.push(std::pair<dist_t, labeltype>(rez.first, getExternalLabel(rez.second)));
                top_candidates.pop();
            }
            return result;
        };


        int
        searchKnnPlain4NDC(const void *query_data, size_t ef) const {

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            return searchBaseLayer4NDC(currObj, query_data, ef);
        };

                //plain
        std::priority_queue<std::pair<dist_t, labeltype >>
        searchKnnPlainRandEp(void *query_data, size_t k, int adaptive=0, Metric* metric = nullptr, int ef = 0) const {
            size_t use_ef = ef >0 ? ef : ef_;
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            if (cur_element_count == 0) return result;

            //max heap
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            // std::cerr << currObj << ",";
            
            {
                {
                    top_candidates=searchBaseLayerSTRandEp<false,true>(query_data, std::max(use_ef, k), metric);

                }
                
            }

            //cerr << "search baselayer succeed!" << endl;
            while (top_candidates.size() > k) {
                top_candidates.pop();
            }
            while (top_candidates.size() > 0) {
                std::pair<dist_t, tableint> rez = top_candidates.top();
                result.push(std::pair<dist_t, labeltype>(rez.first, getExternalLabel(rez.second)));
                top_candidates.pop();
            }
            return result;
        };


        std::priority_queue<std::pair<dist_t, labeltype >>
        searchKnnPlainNDC(void *query_data, size_t k, int adaptive=0, Metric* metric = nullptr, int ef = 0, int ndc = 0, FeatureCollector*fc = nullptr) const {
            size_t use_ef = ef >0 ? ef : ef_;
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;
            dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(entry_point), dist_func_param_);

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            // std::cerr << currObj << ",";
            
            top_candidates=searchBaseLayerSTNDCUB<false,true>(currObj, query_data, std::max(use_ef, k), metric, ndc, fc);
                
            

            //cerr << "search baselayer succeed!" << endl;
            while (top_candidates.size() > k) {
                top_candidates.pop();
            }
            while (top_candidates.size() > 0) {
                std::pair<dist_t, tableint> rez = top_candidates.top();
                result.push(std::pair<dist_t, labeltype>(rez.first, getExternalLabel(rez.second)));
                top_candidates.pop();
            }
            return result;
        };

        void
        searchKnnPlain4DynFeat(void *query_data, int k=100, int ndc = 200, FeatureCollector*fc = nullptr) const {
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;
            dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(entry_point), dist_func_param_);

            searchBaseLayer4DynFeat(currObj, query_data, k, ndc, fc);
        };

        void
        searchKnnPlain4SteinerFeat(void *query_data, int k=5, FeatureCollector*fc = nullptr) const {
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            searchBaseLayer4SteinerFeat(currObj, query_data, k, fc);
        };

        bool endor_hierarchy = false;
        tableint endor_entry(const void* query, int& count) const {
            count=0; tableint node=enterpoint_node_;
            if(!endor_hierarchy) return node;
            dist_t best=fstdistfunc_(query,getDataByInternalId(node),dist_func_param_);++count;
            for(int level=maxlevel_;level>0;--level) {
                bool changed=true;
                while(changed){changed=false;auto links=get_linklist(node,level);int n=getListCount(links);auto ids=reinterpret_cast<tableint*>(links+1);
                    for(int j=0;j<n;++j){dist_t d=fstdistfunc_(query,getDataByInternalId(ids[j]),dist_func_param_);++count;if(d<best){best=d;node=ids[j];changed=true;}}
                }
            }return node;
        }

        vector<int>
        searchKnnPlain4SteinerDelta0PredictionFeat(const void *query_data, int k, int update_k=10, int window_size=5, int max_delta0 = 800, FeatureCollector*fc = nullptr, int min_ndc = 0) const {
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            int upper_count=0;
            unsigned entry_point = endor_entry(query_data,upper_count);
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            auto features=searchBaseLayer4SteinerDelta0PredictionFeat(currObj, query_data, k, update_k, window_size, max_delta0, fc, min_ndc);
            if(fc) fc->converge_ndc += upper_count;
            return features;
        };

        int
        searchKnnPlain4PredictionMomentNDC(const void *query_data, int k, int update_k=10, int window_size=5) const {
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;
            return 0;
            // return searchBaseLayer4PredictionMomentNDC(currObj, query_data, k, update_k, window_size);
        };

        vector<int>
        searchKnnPlain4SteinerDelta0PredictionFeatGamma(void *query_data, int k, float gamma, int node_num, FeatureCollector*fc = nullptr) const {
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            return searchBaseLayer4SteinerDelta0PredictionFeatGamma(currObj, query_data, k, gamma, node_num, fc);
        };

        vector<int>
        searchKnnPlain4SteinerDelta0PredictionFeatEf(void *query_data, int k, int ef, int node_num, FeatureCollector*fc = nullptr) const {
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            return searchBaseLayer4SteinerDelta0PredictionFeatEf(currObj, query_data, k, ef, node_num, fc);
        };


        vector<int>
        searchKnnPlain4SteinerDelta0PredictionFeatNDCUB(void *query_data, int k, int ndc_ub, int node_num, FeatureCollector*fc = nullptr) const {
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            return searchBaseLayer4SteinerDelta0PredictionFeatNDCUB(currObj, query_data, k, ndc_ub, node_num, fc);
        };

        int
        searchKnnPlain4FindGamma(const void *query_data, int k, float gamma) const {
            // std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            return searchBaseLayer4FindGamma(currObj, query_data, k, gamma);
        };

        int
        searchKnnPlain4FindNDC(const void *query_data, int k, int ndcub) const {
            // std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            return searchBaseLayer4FindGamma(currObj, query_data, k, ndcub);
        };

        void
        searchKnnPlain4LAETFeatGamma(void *query_data, float gamma, FeatureCollector*fc = nullptr) const {
            // std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;
            // cerr << getCurrentRSS() << endl;

            searchBaseLayer4LAETFeatGamma(currObj, query_data, 100, gamma, fc);
            // cerr << getCurrentRSS() << endl;
        };

        void
        searchKnnPlain4LAETFeatNDC(void *query_data, int ndc_ub, FeatureCollector*fc = nullptr) const {
            // std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            // unsigned entry_point = 0;
            // cout << entry_point << ":";

            // tableint currObj = entry_point;
            tableint currObj = enterpoint_node_;
            // cerr << getCurrentRSS() << endl;

            searchBaseLayer4LAETFeatNDC(currObj, query_data, 100, ndc_ub, fc);
            // cerr << getCurrentRSS() << endl;
        };

         int
        searchKnnPlain4CandListAndMaxSubgraph(void *query_data, int k, int bound_len = 10, int window_size = 5, FeatureCollector*fc = nullptr) const {
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            return searchBaseLayer4CandListAndMaxSubgraph(currObj, query_data, k, bound_len, window_size, fc);
        };

         vector<int>
        searchKnnPlain4CandListAndMaxSubgraphSmallEf(void *query_data, int ef, bool full=false, FeatureCollector*fc = nullptr) const {
            // std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            return searchBaseLayer4CandListAndMaxSubgraphSmallEf(currObj, query_data, ef, full, fc);
        };

         vector<int>
        searchKnnPlain4CandListAndMaxSubgraphGamma(void *query_data, float gamma, FeatureCollector*fc = nullptr) const {
            // std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            return searchBaseLayer4CandListAndMaxSubgraphGamma(currObj, query_data, gamma, fc);
        };


         vector<int>
        searchKnnPlain4CandListAndMaxSubgraphAdapt(void *query_data, int ef, FeatureCollector*fc = nullptr) const {
            // std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            return searchBaseLayer4CandListAndMaxSubgraphAdapt(currObj, query_data, ef, fc);
        };


         vector<int>
        searchKnnPlain4CandListAndMaxSubgraphFlann(void *query_data, int ef, int max_flann_candidates,
                                                    vector<int>& partition_indices, vector<vector<int>>& inverted_list,
                                                    FeatureCollector*fc = nullptr) const {
            // std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            return searchBaseLayer4CandListAndMaxSubgraphFlann(currObj, query_data, ef, max_flann_candidates, partition_indices, inverted_list, fc);
        };
        
         vector<int>
        searchKnnPlain4CandListAndMaxSubgraphFlannPlus(void *query_data, int ef, int max_flann_candidates,
                                                    vector<int>& partition_indices, vector<vector<int>>& inverted_list,
                                                    vector<int>& partitions,
                                                    FeatureCollector*fc = nullptr) const {
            // std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            return searchBaseLayer4CandListAndMaxSubgraphFlannPlus(currObj, query_data, ef, max_flann_candidates, partition_indices, inverted_list, partitions, fc);
        };
        
        
        // deprecated 
        int
        searchKnnPlain4SteinerSubgraph(void *query_data, int k, FeatureCollector*fc = nullptr) const {
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            return searchBaseLayer4SteinerSubgraph(currObj, query_data, k, fc);
        };

        int
        searchKnnPlain4SteinerSubgraphFromCand(void *query_data, int k, int delta, FeatureCollector*fc = nullptr) const {
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;

            return searchBaseLayer4SteinerSubgraphFromCand(currObj, query_data, k, delta, fc);
        };

        void
        searchKnnPlain4ConvergeCurves(void *query_data, std::vector<size_t>& gt, int recall_target, 
                                            FeatureCollector*fc = nullptr) const {
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            // if (cur_element_count == 0) return result;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;
            std::unordered_set<size_t> gt_set(gt.begin(), gt.end());

            searchBaseLayer4ConvergeCurves(currObj, query_data, gt_set, recall_target, fc);
        };

        void
        searchKnnPlain4LAETLable(void *query_data, size_t nn, FeatureCollector*fc = nullptr) const {
            // size_t use_ef = ef >0 ? ef : ef_;
            // std::priority_queue<std::pair<dist_t, labeltype >> result;
            if (cur_element_count == 0) return;

            // randomly select entry point
            // std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            // unsigned entry_point = distribution(gen);
            // unsigned entry_point = 0;
            unsigned entry_point = enterpoint_node_;
            // cout << entry_point << ":";

            tableint currObj = entry_point;
            auto nn_id = getInternalId(nn);
            
            searchBaseLayer4LAETLabel(currObj, query_data, nn_id, fc);
                
        };

        int
        searchKnnPlain4steinerLable(void *query_data,  std::vector<size_t>& gt, int recall_target, int ef = 5000) const {
            if (cur_element_count == 0) return -1;

            // Use the designated entry point (for Vamana, this is the medoid)
            int upper_count=0;
            tableint currObj = endor_entry(query_data,upper_count);
            std::unordered_set<size_t> gt_set(gt.begin(), gt.end());
            float max_knn_dist = 0;
            for(auto gt_id:gt){
                auto dist = fstdistfunc_(query_data, getDataByInternalId(getInternalId(gt_id)), dist_func_param_);
                if(dist > max_knn_dist) max_knn_dist = dist;
            }
            
            return std::min(200000, upper_count+searchBaseLayer4SteinerLabel(currObj, query_data, gt_set, recall_target, max_knn_dist));
                        };

        int
        searchKnnPlain4LabelWithSnapshots(void *query_data, std::vector<size_t>& gt, int recall_target,
                                          int update_threshold, int window_size, int refine_step,
                                          std::vector<std::vector<double>>* snapshots) const {
            if (cur_element_count == 0) return -1;
            tableint currObj = enterpoint_node_;
            std::unordered_set<size_t> gt_set(gt.begin(), gt.end());
            float max_knn_dist = 0;
            for (auto gt_id : gt) {
                auto dist = fstdistfunc_(query_data, getDataByInternalId(getInternalId(gt_id)), dist_func_param_);
                if (dist > max_knn_dist) max_knn_dist = dist;
            }
            return searchBaseLayer4LabelWithSnapshots(
                currObj, query_data, gt_set, recall_target, max_knn_dist,
                update_threshold, window_size, refine_step, snapshots);
        }

        std::vector<int>
        searchKnnWithPrediction(void *query_data, size_t k, int prediction, int prediction_moment, Metric *metric = nullptr) const {
            vector<int> result(k);
            if (cur_element_count == 0) return result;
            unsigned entry_point = 0;
            // cout << entry_point << ":";

            tableint currObj = entry_point;
            auto top_candidates=searchBaseLayerWithPrediction(currObj, query_data, k, prediction, prediction_moment, metric);

            while (top_candidates.size() > k) {
                top_candidates.pop();
            }

            result.resize(top_candidates.size());

            int i = top_candidates.size() - 1;
            while (top_candidates.size() > 0 && i >=0) {
                std::pair<dist_t, tableint> rez = top_candidates.top();
                result[i] = rez.second;
                top_candidates.pop();
                i--;
            }
            return result;
        };



#ifdef DEEP_QUERY
        //plain
        std::priority_queue<std::pair<dist_t, labeltype >>
        searchKnnPlainDEEP_QUERY(void *query_data, size_t k, std::priority_queue<std::pair<dist_t, labeltype >>&gt_input) const {
            
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            if (cur_element_count == 0) return result;

            // randomly select entry point
            std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            unsigned entry_point = distribution(gen);
            entry_point = 326598;
            
            tableint currObj = entry_point;
#ifdef COUNT_DIST_TIME
            StopW stopw = StopW();
#endif
#ifndef ED2IP
            dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(entry_point), dist_func_param_);
#else
            dist_t curdist = hnswlib::L2Sqr_by_IP(query_data, getDataByInternalId(entry_point), getExternalLabel(entry_point), dist_func_param_);
#endif
#ifdef COUNT_DIST_TIME
            adsampling::distance_time += stopw.getElapsedTimeMicro();
#endif
            adsampling::tot_dist_calculation ++;
            adsampling::tot_full_dist++;
            //max heap
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            // std::cerr << currObj << ",";
            
            {
                #ifdef STAT_QUERY
                top_candidates=searchBaseLayerST_STAT_QUERY<false,true>(currObj, query_data, std::max(ef_, k), k);
                #else
                std::unordered_map<tableint, dist_t> gt;
                while (gt_input.size() > 0) {
                    auto rez = gt_input.top();
                    gt[rez.second] = rez.first;
                    gt_input.pop();
                }
                top_candidates=searchBaseLayerST_DEEP_QUERY<false,true>(currObj, query_data, std::max(ef_, k), k, gt);
                #endif
            }

            //cerr << "search baselayer succeed!" << endl;
            while (top_candidates.size() > k) {
                top_candidates.pop();
            }
            while (top_candidates.size() > 0) {
                std::pair<dist_t, tableint> rez = top_candidates.top();
                result.push(std::pair<dist_t, labeltype>(rez.first, getExternalLabel(rez.second)));
                top_candidates.pop();
            }
            return result;
        };

#endif


        void
        searchKnnPlain4Usage(void *query_data, std::vector<unsigned>&result, int ef = 0) const {
            auto k = result.size();
            size_t use_ef = ef >0 ? ef : ef_;
            if (cur_element_count == 0) return;

            // randomly select entry point
            std::uniform_int_distribution<int> distribution(0, cur_element_count - 1);
            unsigned entry_point = distribution(gen);
            // cout << entry_point << ":";

            tableint currObj = entry_point;
            dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(entry_point), dist_func_param_);
            //max heap
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            if(use_ef >= k) top_candidates=searchBaseLayerST4Usage<false,true>(currObj, query_data, std::max(use_ef, k));
            else top_candidates=searchBaseLayernStep<false,true>(currObj, query_data, use_ef, k, nullptr);

                

            //cerr << "search baselayer succeed!" << endl;
            while (top_candidates.size() > k) {
                top_candidates.pop();
            }
            int cur_k = k - 1;
            while (top_candidates.size() > 0) {
                std::pair<dist_t, tableint> rez = top_candidates.top();
                result[cur_k--] = getExternalLabel(rez.second);
                top_candidates.pop();
            }
        };


        void checkIntegrity(){
            int connections_checked=0;
            std::vector <int > inbound_connections_num(cur_element_count,0);
            for(int i = 0;i < cur_element_count; i++){
                for(int l = 0;l <= element_levels_[i]; l++){
                    linklistsizeint *ll_cur = get_linklist_at_level(i,l);
                    int size = getListCount(ll_cur);
                    tableint *data = (tableint *) (ll_cur + 1);
                    std::unordered_set<tableint> s;
                    for (int j=0; j<size; j++){
                        assert(data[j] > 0);
                        assert(data[j] < cur_element_count);
                        assert (data[j] != i);
                        inbound_connections_num[data[j]]++;
                        s.insert(data[j]);
                        connections_checked++;

                    }
                    assert(s.size() == size);
                }
            }
            if(cur_element_count > 1){
                int min1=inbound_connections_num[0], max1=inbound_connections_num[0];
                for(int i=0; i < cur_element_count; i++){
                    assert(inbound_connections_num[i] > 0);
                    min1=std::min(inbound_connections_num[i],min1);
                    max1=std::max(inbound_connections_num[i],max1);
                }
                std::cout << "Min inbound: " << min1 << ", Max inbound:" << max1 << "\n";
            }
            std::cout << "integrity ok, checked " << connections_checked << " connections\n";

        }

        void getDegrees(vector<int>& out_degree, vector<int>&in_degree){
            for(int i = 0;i < cur_element_count; i++){
                int *data = (int *) get_linklist0(i);
                size_t size = getListCount((linklistsizeint*)data);
                out_degree[i] = size;
                for(int j = 1; j <= size; ++j)
                    in_degree[data[j]]++;
            }
        }

        void printGraph(int num = -1){
            if(num == -1) num = cur_element_count;
            for(int i = 0;i < num; i++){
                int *data = (int *) get_linklist0(i);
                size_t size = getListCount((linklistsizeint*)data);
                cout << i << ": ";
                for(int j = 1; j <= size; ++j)
                    cout << data[j] << ",";
                cout << endl;       
            }
        }

    };

}
