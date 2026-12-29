#pragma once
#ifndef MATRIX_HPP_
#define MATRIX_HPP_
#define VERBOSE
#include <cstddef>
#include <iostream>
#include <fstream>
#include <cmath>
#include <random>
#include <cstring>
#include <assert.h>
#include "Eigen/Dense"

template <typename T>
class Matrix
{
private:

public:
    T* data;
    size_t n;
    size_t d;
    size_t M, Ks, sub_vec_len;

    Matrix(); // Default
    Matrix(char * data_file_path, int N = -1); // IO
    Matrix(const char * data_file_path, int N=-1); // IO
    Matrix(const char * data_file_path, int start, int N); // IO
    Matrix(char * data_file_path, bool is_bin, int N); // IO from fbin
    Matrix(size_t n, size_t d); // Matrix of size n * d

    // Deconstruction
    ~Matrix(){ delete [] data;}

    Matrix & operator = (const Matrix &X){
        delete [] data;
        n = X.n;
        d = X.d;
        data = new T [n*d];
        memcpy(data, X.data, sizeof(T) * n * d);
        return *this;
    }
    
    void mul(const Matrix<T> &A, Matrix<T> &result) const;
    float dist(size_t a, const Matrix<T> &B, size_t b) const;
    void read_bin(const char *data_file_path);
    void read_bin(const char *data_file_path, int start, int N);
    T* operator[](int row){
        return data + (row * d);
    }
};

template <typename T>
Matrix<T>::Matrix(){
    n = 0;
    d = 0;
    data = NULL;
}

template <typename T>
void Matrix<T>::read_bin(const char *data_file_path){
    n = 0;
    d = 0;
    data = NULL;

    std::ifstream in(data_file_path, std::ios::binary);
    in.read((char*)&n, 4);
    in.read((char*)&d, 4);

    #ifdef VERBOSE
    std::cerr << data_file_path << "; Dimensionality - " <<  d << "; Cardinality - " << n << std::endl;
    #endif
    data = new T [(size_t)n * (size_t)d];
    in.read((char*)data, (size_t)n * (size_t)d * sizeof(T));
    in.close();
}

template <typename T>
void Matrix<T>::read_bin(const char *data_file_path, int start, int N){
    n = 0;
    d = 0;
    data = NULL;

    std::ifstream in(data_file_path, std::ios::binary);
    int total_n;
    in.read((char*)&total_n, 4);
    in.read((char*)&d, 4);

    if(N > total_n - start){
        std::cerr << "N is too large, exceed the size of the matrix" << std::endl;
        exit(1);
    }
    n = (N != -1) ? N : total_n - start;

    #ifdef VERBOSE
    std::cerr << data_file_path << std::endl;
    std::cerr << "Dimensionality - " <<  d << ", total " << total_n << std::endl;
    std::cerr << "Read from " << start << " to " << start + n << std::endl;
    #endif
    data = new T [(size_t)n * (size_t)d];

    in.seekg(8 + (size_t)start * (size_t)d * sizeof(T), std::ios::beg);
    in.read((char*)data, (size_t)n * (size_t)d * sizeof(T));
    in.close();
}

template <typename T>
Matrix<T>::Matrix(char *data_file_path, int N){
    n = 0;
    d = 0;
    data = NULL;

    std::string filename(data_file_path);
    std::string extension = "bin";
    size_t pos = filename.length() - extension.length();
    if (pos != std::string::npos && filename.substr(pos) == extension) {
        #ifdef VERBOSE
        std::cerr << "The filename ends with bin" << std::endl;
        #endif
        read_bin(data_file_path, 0, N);
        return;
    }
    std::cerr << "The filename does not end with bin" << std::endl;

    std::ifstream in(data_file_path, std::ios::binary);
    if (!in.is_open()) { std::cerr << "open file error: " << data_file_path << std::endl; exit(-1); }

    in.read((char*)&d, 4);
    in.seekg(0, std::ios::end);
    size_t fsize = (size_t)in.tellg();
    n = fsize / ((d + 1) * sizeof(T));
    if (N != -1 && N <= (int)n) n = N;

    data = new T [(size_t)n * (size_t)d];
    #ifdef VERBOSE
    std::cerr << data_file_path << std::endl;
    std::cerr << "Dimensionality - " << d << std::endl;
    std::cerr << "Cardinality - " << n << std::endl;
    #endif
    in.seekg(0, std::ios::beg);
    for (size_t i = 0; i < n; i++) {
        in.seekg(4, std::ios::cur);
        in.read((char*)(data + i * d), d * sizeof(T));
    }
    in.close();
}

template <typename T>
Matrix<T>::Matrix(const char *data_file_path, int N){
    n = 0;
    d = 0;
    data = NULL;

    std::string filename(data_file_path);
    std::string extension = "bin";
    size_t pos = filename.length() - extension.length();
    if (pos != std::string::npos && filename.substr(pos) == extension) {
        #ifdef VERBOSE
        std::cerr << "The filename ends with bin" << std::endl;
        #endif
        read_bin(data_file_path);
        return;
    }
    std::cerr << "The filename does not end with bin" << std::endl;

    std::ifstream in(data_file_path, std::ios::binary);
    if (!in.is_open()) { std::cerr << "open file error: " << data_file_path << std::endl; exit(-1); }

    in.read((char*)&d, 4);
    in.seekg(0, std::ios::end);
    size_t fsize = (size_t)in.tellg();
    n = fsize / ((d + 1) * sizeof(T));
    if (N != -1 && N <= (int)n) n = N;

    data = new T [(size_t)n * (size_t)d];
    #ifdef VERBOSE
    std::cerr << data_file_path << std::endl;
    std::cerr << "Cardinality - " << n << "; Dimensionality - " << d << std::endl;
    #endif
    in.seekg(0, std::ios::beg);
    for (size_t i = 0; i < n; i++) {
        in.seekg(4, std::ios::cur);
        in.read((char*)(data + i * d), d * sizeof(T));
    }
    in.close();
}

template <typename T>
Matrix<T>::Matrix(const char *data_file_path, int start, int N){
    n = 0;
    d = 0;
    data = NULL;

    std::string filename(data_file_path);
    std::string extension = "bin";
    size_t pos = filename.length() - extension.length();
    if (pos != std::string::npos && filename.substr(pos) == extension) {
        #ifdef VERBOSE
        std::cerr << "The filename ends with bin" << std::endl;
        #endif
        read_bin(data_file_path, start, N);
        return;
    }
    #ifdef VERBOSE
    std::cerr << "The filename does not end with bin, read it like vecs" << std::endl;
    #endif

    std::ifstream in(data_file_path, std::ios::binary);
    if (!in.is_open()) { std::cerr << "open file error: " << data_file_path << std::endl; exit(-1); }

    in.read((char*)&d, 4);
    in.seekg(0, std::ios::end);
    size_t total_n = (size_t)in.tellg() / ((d + 1) * sizeof(T));
    assert(total_n >= (size_t)start);
    n = total_n - start;
    if (N != -1) {
        assert(total_n >= (size_t)(N + start));
        n = N;
    }

    data = new T [(size_t)n * (size_t)d];
    #ifdef VERBOSE
    std::cerr << data_file_path << std::endl;
    std::cerr << "Dimensionality - " << d << std::endl;
    std::cerr << "total cardinality - " << total_n << " start from " << start << " read " << n << std::endl;
    #endif
    in.seekg((size_t)start * (d + 1) * sizeof(T), std::ios::beg);
    for (size_t i = 0; i < n; i++) {
        in.seekg(4, std::ios::cur);
        in.read((char*)(data + i * d), d * sizeof(T));
    }
    in.close();
}

template <typename T>
Matrix<T>::Matrix(char *data_file_path, bool is_bin, int N){
    std::string filename(data_file_path);
    std::string extension = "bin";
    size_t pos = filename.length() - extension.length();

    n = 0;
    d = 0;
    data = NULL;

    if (pos == std::string::npos || filename.substr(pos) != extension) {
        std::cout << "The filename does not end with bin" << std::endl;
        exit(-1);
    }
    std::cout << "The filename ends with bin" << std::endl;

    std::ifstream in(data_file_path, std::ios::binary);
    if (!in.is_open()) { std::cerr << "open file error: " << data_file_path << std::endl; exit(-1); }

    in.read((char*)&n, 4);
    in.read((char*)&d, 4);
    assert((int)n >= N);

    data = new T [(size_t)N * (size_t)d];
    #ifdef VERBOSE
    std::cerr << data_file_path << "; Dimensionality - " << d << "; Cardinality - " << n << "; We read - " << N << std::endl;
    #endif
    n = N;
    in.read((char*)data, (size_t)n * (size_t)d * sizeof(T));
    in.close();
}

template <typename T>
Matrix<T>::Matrix(size_t _n,size_t _d){
    n = _n;
    d = _d;
    data = new T [n * d];
}

template<typename T>
Matrix<T> mul(const Matrix<T> &A, const Matrix<T> &B){

    Eigen::MatrixXf _A(A.n, A.d);
    Eigen::MatrixXf _B(B.n, B.d);
    Eigen::MatrixXf _C(A.n, B.d);

    for(int i=0;i<A.n;i++)
        for(int j=0;j<A.d;j++)
            _A(i,j)=A.data[i*A.d+j];
    
    for(int i=0;i<B.n;i++)
        for(int j=0;j<B.d;j++)
            _B(i,j)=B.data[i*B.d+j];

    _C = _A * _B;

    Matrix<T> result(A.n, B.d);

    for(int i=0;i<A.n;i++)
        for(int j=0;j<B.d;j++)
            result.data[i*B.d+j] = _C(i,j);
    
    return result;
}

template<typename T>
float* vec_len(const Matrix<T> &A){

    Eigen::MatrixXf _A(A.n, A.d);

    float* result = new float[A.n];

    for(int i=0;i<A.n;i++)
        for(int j=0;j<A.d;j++)
            _A(i,j)=A.data[i*A.d+j];
    
    for(int i = 0; i < A.n; i++){
        result[i] = _A.row(i).squaredNorm();
    }
    
    return result;
}

template<typename T>
Matrix<float> to_paa(const Matrix<T> &A, unsigned seg_num){

    Matrix<float> result(A.n, seg_num);

    unsigned len_per_seg = A.d / seg_num;

    int s, i;
    float* ele;
    float* vec;
    for(int i =0 ;i < A.n; i++){  
        vec = A.data + i * A.d;   
        for (s=0; s<seg_num; s++) {
            ele = result.data + i * seg_num + s;
            *ele = 0;
            for (int j=0; j < len_per_seg; j++) {
                *ele += vec[(s * len_per_seg)+j];
            }
            *ele /= len_per_seg;
        }

    }
    
    return result;
}

template<typename T>
Matrix<float> to_paa_positions(const Matrix<T> &A, unsigned seg_num, unsigned* order){

    Matrix<float> result(A.n, seg_num);

    unsigned len_per_seg = A.d / seg_num;

    int s, i;
    float* ele;
    float* vec;
    for(int i =0 ;i < A.n; i++){  
        vec = A.data + i * A.d;   
        for (s=0; s<seg_num; s++) {
            ele = result.data + i * seg_num + s;
            *ele = 0;
            for (int j=0; j < len_per_seg; j++) {
                *ele += vec[order[(s * len_per_seg)+j]];
            }
            *ele /= len_per_seg;
        }

    }
    
    return result;
}

template <typename T>
float Matrix<T>::dist(size_t a, const Matrix<T> &B, size_t b)const{
    float dist = 0;
    for(size_t i=0;i<d;i++){
        dist += (data[a * d + i] - B.data[b * d + i]) * (data[a * d + i] - B.data[b * d + i]);
    }   
    return dist;
}

#endif
