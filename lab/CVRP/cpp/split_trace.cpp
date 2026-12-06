// Supplemental exact decoder; the supplied fitness evaluator is unchanged.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <limits>
namespace py=pybind11;
class SplitTrace {
    std::vector<double> depot, demand;
    std::vector<std::vector<double>> distance;
    double capacity;
public:
    SplitTrace(std::vector<double> d, std::vector<std::vector<double>> m,
               std::vector<double> q, double c):depot(d), demand(q),distance(m),capacity(c){}
    std::pair<double,std::vector<int>> split(const std::vector<int>& p) const {
        const int n=demand.size();
        if(p.size()!=demand.size()) throw py::value_error("Wrong permutation size");
        std::vector<bool> seen(n,false);
        for(int v:p){if(v<0||v>=n||seen[v])throw py::value_error("Invalid permutation");seen[v]=true;}
        std::vector<double> dp(n+1,std::numeric_limits<double>::infinity());
        std::vector<int> previous(n+1,0);dp[0]=0;
        for(int end=0;end<n;++end){
            double load=0,chain=0;
            for(int start=end;start>=0;--start){
                load+=demand[p[start]];
                if(load>capacity) break;
                double route=depot[p[start]]+chain+depot[p[end]];
                double candidate=dp[start]+route;
                // Same traversal and strict comparison as ProblemInstance._optimal_split.
                if(candidate<dp[end+1]){dp[end+1]=candidate;previous[end+1]=start;}
                if(start>0)chain+=distance[p[start-1]][p[start]];
            }
        }
        return {dp[n],previous};
    }
};
PYBIND11_MODULE(_split_trace,m){
    py::class_<SplitTrace>(m,"SplitTrace")
        .def(py::init<std::vector<double>,std::vector<std::vector<double>>,std::vector<double>,double>())
        .def("split",&SplitTrace::split);
}
