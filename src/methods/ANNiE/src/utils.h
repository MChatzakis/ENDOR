#pragma once
#include <chrono>
#include <queue>
#include<vector>
#include <string>
#include <sstream>
#include <fstream>
#include <iostream>
#include <unordered_set>
#include <unordered_map>
#include <climits>
#define RESET   "\033[0m"
#define BLACK   "\033[30m"      /* Black */
#define RED     "\033[31m"      /* Red */
#define GREEN   "\033[32m"      /* Green */
#define YELLOW  "\033[33m"      /* Yellow */
#define BLUE    "\033[34m"      /* Blue */
#define MAGENTA "\033[35m"      /* Magenta */
#define CYAN    "\033[36m"      /* Cyan */
#define WHITE   "\033[37m"      /* White */
#define BOLDBLACK   "\033[1m\033[30m"      /* Bold Black */
#define BOLDRED     "\033[1m\033[31m"      /* Bold Red */
#define BOLDGREEN   "\033[1m\033[32m"      /* Bold Green */
#define BOLDYELLOW  "\033[1m\033[33m"      /* Bold Yellow */
#define BOLDBLUE    "\033[1m\033[34m"      /* Bold Blue */
#define BOLDMAGENTA "\033[1m\033[35m"      /* Bold Magenta */
#define BOLDCYAN    "\033[1m\033[36m"      /* Bold Cyan */
#define BOLDWHITE   "\033[1m\033[37m"      /* Bold White */

#ifndef WIN32
#include<sys/resource.h>
#endif

extern
void write_ivecs(const char* fname, std::vector<std::vector<int>>& res){
    std::cerr << "write to " << fname << std::endl;
    std::ofstream fout(fname, std::ios::binary);
    int n = res.size();
    int d = res[0].size();

    for(auto& r: res){
        fout.write(reinterpret_cast<char*>(&d), sizeof(int));
        fout.write(reinterpret_cast<char*>(r.data()), r.size() * sizeof(int));
    }
    fout.close();
}

extern
void write_fvecs(const char* fname, std::vector<std::vector<float>>& res){
    std::cerr << "write to " << fname << std::endl;
    std::ofstream fout(fname, std::ios::binary);
    int n = res.size();
    int d = res[0].size();

    for(auto& r: res){
        fout.write(reinterpret_cast<char*>(&d), sizeof(int));
        fout.write(reinterpret_cast<char*>(r.data()), r.size() * sizeof(float));
    }
    fout.close();
}

extern
void write_fvecs(const char* fname,float* res, int n, int d){
    std::cerr << "write to " << fname << std::endl;
    std::ofstream fout(fname, std::ios::binary);

    for(int i = 0; i < n; ++i){
        if(i % 1000000 == 0)
            std::cerr << i << " / " << n << std::endl;
        fout.write(reinterpret_cast<char*>(&d), sizeof(int));
        fout.write(reinterpret_cast<char*>(res + i * d), d * sizeof(float));
    }
    fout.close();
}

extern
std::vector<int>* read_ibin_simple(const char* fname){
    std::cerr << "read from " << fname << std::endl;
    std::ifstream fin(fname, std::ios::binary);
    int n;
    // get n by the size of the file
    fin.seekg(0, std::ios::end);
    n = fin.tellg() / sizeof(int);
    fin.seekg(0, std::ios::beg);
    std::cerr << "n: " << n << std::endl;
    std::vector<int>* res = new std::vector<int>(n, 0);
    for(int i = 0; i < n; i++){
        int _;
        fin.read(reinterpret_cast<char*>(&_), sizeof(_));
        (*res)[i] = _;
    }
    fin.close();
    return res;
}

extern
std::vector<float>* read_fbin_simple(const char* fname){
    std::cerr << "read from " << fname << std::endl;
    std::ifstream fin(fname, std::ios::binary);
    if (!fin.is_open()) {
        std::cerr << "open file error: " << fname << std::endl;
        exit(-1);
        return nullptr;
    }
    int n;
    // get n by the size of the file
    fin.seekg(0, std::ios::end);
    n = fin.tellg() / sizeof(int);
    fin.seekg(0, std::ios::beg);
    std::cerr << "n: " << n << std::endl;
    std::vector<float>* res = new std::vector<float>(n, 0);
    for(int i = 0; i < n; i++){
        float _;
        fin.read(reinterpret_cast<char*>(&_), sizeof(_));
        (*res)[i] = _;
    }
    fin.close();
    return res;
}

extern
void write_ibin_simple(const char* fname, std::vector<int>& res){
    std::cerr << "write to " << fname << std::endl;
    std::ofstream fout(fname, std::ios::binary);
    for(auto& r: res){
        fout.write(reinterpret_cast<char*>(&r), sizeof(r));
    }
    fout.close();
}


typedef std::pair<float, size_t> Result;
typedef std::priority_queue<Result> ResultHeap; 

struct Metric{
    int ndc = 0;

    void clear(){
        ndc = 0;
    }
};

struct FeatureCollector{
    int converge_ndc = 0, converge_hop = 0, subgraph_size = 0, nnset_updates = 0;;
    std::vector<float>converge_hop_distances{}, converge_hop_bsf_dists{}, converge_hop_ndcs{};
    std::vector<int>converge_hop_ids{}, converge_hop_recalls{};
    std::vector<int>converge_nn_ids{};
    std::vector<int>candidates{}, cut{};
    std::vector<float>candidates_dists{};
    std::vector<float>converge_nn_dists{};
    std::vector<std::pair<int,int>> steiner_subgraph{};
    std::vector<int> visited_topk{}, visited_all{}, eligible_size{};
    // feature collection time
    long feat_time = 0, feat_time2 = 0;

    int ndc_until_1NN = 0;
    float dist_start = 0;
    float dist_200DC_1nn = 0, dist_200DC_10nn = 0, dist_100DC_1nn = 0, dist_100DC_10nn = 0,
        dist_300DC_1nn = 0, dist_300DC_10nn = 0, dist_400DC_1nn = 0, dist_400DC_10nn = 0;

    void clear(){
        ndc_until_1NN = 0;
        dist_start = 0;
        dist_200DC_1nn = 0;
        dist_200DC_10nn = 0;
        dist_100DC_1nn = 0;
        dist_100DC_10nn = 0;
        dist_300DC_1nn = 0;
        dist_300DC_10nn = 0;
        dist_400DC_1nn = 0;
        dist_400DC_10nn = 0;
    }
};

extern
std::vector<std::string> split_csv_line(const std::string &line) {
    std::vector<std::string> result;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) {
        result.push_back(cell);
    }
    return result;
}

// Read CSV file by column names
extern
std::vector<std::vector<std::string>>
read_csv_by_column_names(const std::string &filename, const std::vector<std::string> &col_names, int start_from = 0, int num = INT_MAX) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }

    std::string line;
    if (!std::getline(file, line)) {
        throw std::runtime_error("Empty file or cannot read header: " + filename);
    }

    // Parse header row
    auto headers = split_csv_line(line);
    std::unordered_map<std::string, size_t> header_index;
    for (size_t i = 0; i < headers.size(); ++i) {
        header_index[headers[i]] = i;
    }

    // Map requested column names to indices
    std::vector<size_t> col_indices;
    for (const auto &name : col_names) {
        if (header_index.find(name) == header_index.end()) {
            throw std::runtime_error("Column not found: " + name);
        }
        col_indices.push_back(header_index[name]);
    }

    // Read data rows
    std::vector<std::vector<std::string>> result;
    int i = 0;
    while (std::getline(file, line) && result.size() < num) {
        auto row_values = split_csv_line(line);
        std::vector<std::string> extracted;
        for (size_t idx : col_indices) {
            if (idx < row_values.size()) {
                extracted.push_back(row_values[idx]);
            } else {
                extracted.push_back(""); // missing value
            }
        }
        if(i >= start_from)
            result.push_back(std::move(extracted));
        ++i;
    }

    return result;
}

class StopW {
    std::chrono::high_resolution_clock::time_point time_begin;
public:
    StopW() {
        time_begin = std::chrono::high_resolution_clock::now();
    }

    double getElapsedTimeMicro() {
        std::chrono::high_resolution_clock::time_point time_end = std::chrono::high_resolution_clock::now();
        return (std::chrono::duration_cast<std::chrono::nanoseconds>(time_end - time_begin).count()) / 1e3;
    }

    void reset() {
        time_begin = std::chrono::high_resolution_clock::now();
    }

};

#ifndef WIN32
void GetCurTime( rusage* curTime)
{
	int ret = getrusage( RUSAGE_SELF, curTime);
	if( ret != 0)
	{
		fprintf( stderr, "The running time info couldn't be collected successfully.\n");
		//FreeData( 2);
		exit( 0);
	}
}

/*
* GetTime is used to get the 'float' format time from the start and end rusage structure.
* 
* @Param timeStart, timeEnd indicate the two time points.
* @Param userTime, sysTime get back the time information.
* 
* @Return void.
*/
void GetTime( struct rusage* timeStart, struct rusage* timeEnd, float* userTime, float* sysTime)
{
	(*userTime) = ((float)(timeEnd->ru_utime.tv_sec - timeStart->ru_utime.tv_sec)) + 
		((float)(timeEnd->ru_utime.tv_usec - timeStart->ru_utime.tv_usec)) * 1e-6;
	(*sysTime) = ((float)(timeEnd->ru_stime.tv_sec - timeStart->ru_stime.tv_sec)) +
		((float)(timeEnd->ru_stime.tv_usec - timeStart->ru_stime.tv_usec)) * 1e-6;
}

#endif

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>

#elif defined(__unix__) || defined(__unix) || defined(unix) || (defined(__APPLE__) && defined(__MACH__))

#include <unistd.h>
#include <sys/resource.h>

#if defined(__APPLE__) && defined(__MACH__)
#include <mach/mach.h>

#elif (defined(_AIX) || defined(__TOS__AIX__)) || (defined(__sun__) || defined(__sun) || defined(sun) && (defined(__SVR4) || defined(__svr4__)))
#include <fcntl.h>
#include <procfs.h>

#elif defined(__linux__) || defined(__linux) || defined(linux) || defined(__gnu_linux__)

#endif

#else
#error "Cannot define getPeakRSS( ) or getCurrentRSS( ) for an unknown OS."
#endif


/**
* Returns the peak (maximum so far) resident set size (physical
* memory use) measured in bytes, or zero if the value cannot be
* determined on this OS.
*/
size_t getPeakRSS() {
#if defined(_WIN32)
    /* Windows -------------------------------------------------- */
    PROCESS_MEMORY_COUNTERS info;
    GetProcessMemoryInfo(GetCurrentProcess(), &info, sizeof(info));
    return (size_t)info.PeakWorkingSetSize;

#elif (defined(_AIX) || defined(__TOS__AIX__)) || (defined(__sun__) || defined(__sun) || defined(sun) && (defined(__SVR4) || defined(__svr4__)))
    /* AIX and Solaris ------------------------------------------ */
    struct psinfo psinfo;
    int fd = -1;
    if ((fd = open("/proc/self/psinfo", O_RDONLY)) == -1)
        return (size_t)0L;      /* Can't open? */
    if (read(fd, &psinfo, sizeof(psinfo)) != sizeof(psinfo))
    {
        close(fd);
        return (size_t)0L;      /* Can't read? */
    }
    close(fd);
    return (size_t)(psinfo.pr_rssize * 1024L);

#elif defined(__unix__) || defined(__unix) || defined(unix) || (defined(__APPLE__) && defined(__MACH__))
    /* BSD, Linux, and OSX -------------------------------------- */
    struct rusage rusage;
    getrusage(RUSAGE_SELF, &rusage);
#if defined(__APPLE__) && defined(__MACH__)
    return (size_t)rusage.ru_maxrss;
#else
    return (size_t) (rusage.ru_maxrss * 1024L);
#endif

#else
    /* Unknown OS ----------------------------------------------- */
    return (size_t)0L;          /* Unsupported. */
#endif
}


/**
* Returns the current resident set size (physical memory use) measured
* in bytes, or zero if the value cannot be determined on this OS.
*/
size_t getCurrentRSS() {
#if defined(_WIN32)
    /* Windows -------------------------------------------------- */
    PROCESS_MEMORY_COUNTERS info;
    GetProcessMemoryInfo(GetCurrentProcess(), &info, sizeof(info));
    return (size_t)info.WorkingSetSize;

#elif defined(__APPLE__) && defined(__MACH__)
    /* OSX ------------------------------------------------------ */
    struct mach_task_basic_info info;
    mach_msg_type_number_t infoCount = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
        (task_info_t)&info, &infoCount) != KERN_SUCCESS)
        return (size_t)0L;      /* Can't access? */
    return (size_t)info.resident_size;

#elif defined(__linux__) || defined(__linux) || defined(linux) || defined(__gnu_linux__)
    /* Linux ---------------------------------------------------- */
    long rss = 0L;
    FILE *fp = NULL;
    if ((fp = fopen("/proc/self/statm", "r")) == NULL)
        return (size_t) 0L;      /* Can't open? */
    if (fscanf(fp, "%*s%ld", &rss) != 1) {
        fclose(fp);
        return (size_t) 0L;      /* Can't read? */
    }
    fclose(fp);
    return (size_t) rss * (size_t) sysconf(_SC_PAGESIZE);

#else
    /* AIX, BSD, Solaris, and Unknown OS ------------------------ */
    return (size_t)0L;          /* Unsupported. */
#endif
}