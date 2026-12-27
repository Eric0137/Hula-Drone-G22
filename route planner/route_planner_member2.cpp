// KIG2013 HULA - Member 2 route planning and optimisation (C++17)
// Usage: route_planner practice_edges.csv B2 E08,E11
// Output: JSON on stdout; errors on stderr and a nonzero exit code.
// Graph data and closures are runtime inputs, not hard-coded.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
using namespace std;

struct Edge {
    string id, from, to;
    double distance;
};
struct Link {
    string to, id;
    double distance;
};
using Graph = map<string, vector<Link>>;
struct Path {
    vector<string> nodes;
    vector<string> edges;
    double length = numeric_limits<double>::infinity();
    bool exists() const { return !nodes.empty(); }
};

vector<string> split(const string& line, char separator) {
    vector<string> parts;
    string part;
    istringstream input(line);
    while (getline(input, part, separator)) {
        size_t first = part.find_first_not_of(" \t\r\n");
        size_t last = part.find_last_not_of(" \t\r\n");
        parts.push_back(first == string::npos ? "" : part.substr(first, last-first+1));
    }
    if (!line.empty() && line.back() == separator) parts.push_back("");
    return parts;
}

// 1. Read graph CSV. Each row: edge_id,from,to,distance_m.
vector<Edge> readEdges(const string& filename) {
    ifstream file(filename);
    if (!file) throw runtime_error("Cannot open graph CSV: " + filename);
    vector<Edge> edges;
    set<string> ids;
    set<pair<string,string>> pairs;
    string line;
    bool first = true;
    while (getline(file,line)) {
        if (line.find_first_not_of(" \t\r") == string::npos) continue;
        vector<string> fields = split(line, ',');
        if (first && !fields.empty() && fields[0] == "edge_id") {
            first = false;
            continue;
        }
        first = false;
        if (fields.size()!=4 || fields[0].empty() || fields[1].empty() ||
            fields[2].empty() || fields[1]==fields[2])
            throw runtime_error("Invalid edge row: "+line);
        // The official waypoint names and edge IDs are simple identifiers.
        for (int i=0;i<3;i++)
            if (fields[i].find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") != string::npos)
                throw runtime_error("Invalid waypoint/edge identifier");
        size_t used=0;
        double d=stod(fields[3],&used);
        if (used!=fields[3].size() || !isfinite(d) || d<=0)
            throw runtime_error("Edge distance must be finite and positive");
        if (!ids.insert(fields[0]).second ||
            !pairs.insert(minmax(fields[1],fields[2])).second)
            throw runtime_error("Duplicate edge ID or connection");
        edges.push_back({fields[0],fields[1],fields[2],d});
    }
    if (edges.empty()) throw runtime_error("Empty graph");
    return edges;
}

// 2. Remove closed edges in BOTH directions when building adjacency list.
Graph buildGraph(const vector<Edge>& edges, const set<string>& closed) {
    if (closed.size()>3) throw runtime_error("At most three closures are allowed");
    Graph graph;
    set<string> known;
    for (const Edge& e : edges) {
        graph[e.from]; graph[e.to];
        known.insert(e.id);
        if (closed.count(e.id)) continue;
        graph[e.from].push_back({e.to,e.id,e.distance});
        graph[e.to].push_back({e.from,e.id,e.distance});
    }
    for (const string& id : closed)
        if (!known.count(id)) throw runtime_error("Unknown closed edge: "+id);
    for (const string node : {"S","A","B1","B2","B3"})
        if (!graph.count(node)) throw runtime_error("Missing required waypoint: "+node);
    return graph;
}

// 3. Dijkstra: shortest permitted path using positive edge distances.
// forbiddenEdge is only used for generating alternative paths.
// forbiddenNode prevents a premature return to S on the outbound leg.
Path dijkstra(const Graph& graph, const string& start, const string& goal,
              const string& forbiddenEdge="", const string& forbiddenNode="") {
    if (!graph.count(start)||!graph.count(goal) ||
        start==forbiddenNode || goal==forbiddenNode) return {};
    map<string,double> dist;
    map<string,pair<string,string>> previous;
    for (const auto& entry : graph) dist[entry.first]=numeric_limits<double>::infinity();
    using Item = pair<double,string>;
    priority_queue<Item,vector<Item>,greater<Item>> queue;
    dist[start]=0;
    queue.push({0,start});
    while (!queue.empty()) {
        auto [d,u]=queue.top(); queue.pop();
        if (d>dist[u]) continue;
        if (u==goal) break;
        for (const Link& link : graph.at(u)) {
            if (link.id==forbiddenEdge || link.to==forbiddenNode) continue;
            double next=d+link.distance;
            if (next<dist[link.to]) {
                dist[link.to]=next;
                previous[link.to]={u,link.id};
                queue.push({next,link.to});
            }
        }
    }
    if (!isfinite(dist[goal])) return {};
    Path result;
    result.length=dist[goal];
    string current=goal;
    while (current!=start) {
        result.nodes.push_back(current);
        auto p=previous.at(current);
        result.edges.push_back(p.second);
        current=p.first;
    }
    result.nodes.push_back(start);
    reverse(result.nodes.begin(),result.nodes.end());
    reverse(result.edges.begin(),result.edges.end());
    return result;
}

// 4. Find the best distinct simple path by temporarily excluding
// each edge of the original shortest path, one at a time.
Path alternativePath(const Graph& graph, const Path& shortest,
                     const string& forbiddenNode="") {
    Path best;
    if (!shortest.exists()) return best;
    for (const string& id : shortest.edges) {
        Path candidate=dijkstra(graph,shortest.nodes.front(),shortest.nodes.back(),
                                id,forbiddenNode);
        if (candidate.exists() && candidate.nodes!=shortest.nodes &&
            candidate.length<best.length) best=candidate;
    }
    return best;
}

// Join legs without repeating the shared endpoint.
Path join(const Path& a, const Path& b) {
    if (!a.exists()||!b.exists()||a.nodes.back()!=b.nodes.front()) return {};
    Path result=a;
    result.nodes.insert(result.nodes.end(),b.nodes.begin()+1,b.nodes.end());
    result.edges.insert(result.edges.end(),b.edges.begin(),b.edges.end());
    result.length+=b.length;
    return result;
}

// S -> A is already completed when the prediction is acknowledged.
// The official arena specifies the direct authorised S-A corridor.
Path startLeg(const Graph& graph) {
    for (const Link& link : graph.at("S"))
        if (link.to=="A") return {{"S","A"},{link.id},link.distance};
    throw runtime_error("Required S-A connection unavailable");
}

// Validate every edge and independently sum its distance.
void validateRoute(const Graph& graph, const Path& path, const string& target) {
    if (!path.exists() || path.nodes.size()<4 || path.nodes.front()!="S" ||
        path.nodes[1]!="A" || path.nodes.back()!="S" ||
        find(path.nodes.begin()+2,path.nodes.end()-1,target)==path.nodes.end()-1)
        throw runtime_error("Invalid mission sequence");
    double sum=0;
    for (size_t i=1;i<path.nodes.size();i++) {
        bool found=false;
        for (const Link& link : graph.at(path.nodes[i-1])) {
            if (link.to==path.nodes[i]) { sum+=link.distance; found=true; break; }
        }
        if (!found) throw runtime_error("Route contains a closed or missing edge");
    }
    if (abs(sum-path.length)>1e-8) throw runtime_error("Incorrect route length");
}

// 5. Modelled cost assumptions (NOT measured drone performance).
// Update these with your team's validated measurements/assumptions.
struct CostModel {
    double speed_mps=0.5;       // reference speed in brief
    double detection_s=10.0;    // reference allowance in brief
    double overhead_s=8.0;      // reference allowance in brief
    double fly_W=40.0;          // illustrative assumptions below
    double hover_W=35.0;
    double compute_W=10.0;
    double charging_efficiency=0.85;
    double tariff_RM_per_kWh=0.50;
    double grid_kgCO2e_per_kWh=0.60;
    double lifetime_allocated_non_electricity_RM=3000.0;
    double successful_missions=1000.0;
};
void printNodes(const Path& p) {
    cout<<"[";
    for (size_t i=0;i<p.nodes.size();i++) {
        if (i) cout<<",";
        cout<<'"'<<p.nodes[i]<<'"';
    }
    cout<<"]";
}
void printMetrics(const Path& p, const CostModel& m) {
    if (!p.exists()) { cout<<"null"; return; }
    double travel=p.length/m.speed_mps;
    double hover=m.detection_s+m.overhead_s;
    double total=travel+hover;
    double droneWh=(m.fly_W*travel+m.hover_W*hover)/3600.0;
    double computeWh=m.compute_W*total/3600.0;
    double routeWh=droneWh+computeWh;
    double gridWh=droneWh/m.charging_efficiency+computeWh;
    double electricity=gridWh/1000*m.tariff_RM_per_kWh;
    double cost=m.lifetime_allocated_non_electricity_RM/m.successful_missions+electricity;
    double carbon_g=gridWh*m.grid_kgCO2e_per_kWh;
    cout<<"{\"route_nodes\":"; printNodes(p);
    cout<<",\"path_length_m\":"<<p.length
        <<",\"travel_time_s\":"<<travel<<",\"modelled_time_s\":"<<total
        <<",\"route_energy_Wh\":"<<routeWh<<",\"grid_energy_Wh\":"<<gridWh
        <<",\"electricity_cost_RM\":"<<electricity<<",\"cost_per_successful_mission_RM\":"<<cost
        <<",\"operational_carbon_gCO2e\":"<<carbon_g<<"}";
}
int main(int argc,char* argv[]) {
    try {
        if (argc<3 || argc>5)
            throw runtime_error("Usage: route_planner edges.csv B1|B2|B3 [E08,E11] OR edges.csv MATERIAL closures PLASTIC_BIN,METAL_BIN,PAPER_BIN");
        string target=argv[2];
        // In the live bridge, C++ selects the destination using the actual
        // predicted material and the server's current bin mapping.
        if (argc==5) {
            vector<string> bins=split(argv[4],',');
            if (bins.size()!=3 || set<string>(bins.begin(),bins.end())!=set<string>{"B1","B2","B3"})
                throw runtime_error("Invalid material-to-bin mapping");
            map<string,string> mapping={{"PLASTIC",bins[0]},{"METAL",bins[1]},{"PAPER",bins[2]}};
            if (!mapping.count(target)) throw runtime_error("Invalid material prediction");
            target=mapping.at(target);
        }
        if (target!="B1" && target!="B2" && target!="B3")
            throw runtime_error("Destination must be B1, B2 or B3");
        set<string> closed;
        if (argc>=4 && string(argv[3])!="" && string(argv[3])!="-" && string(argv[3])!="NONE")
            for (const string& id : split(argv[3],',')) {
                if (id.empty() || !closed.insert(id).second)
                    throw runtime_error("Empty or duplicate closure");
            }
        Graph graph=buildGraph(readEdges(argv[1]),closed);
        Path start=startLeg(graph);
        Path outbound=dijkstra(graph,"A",target,"","S");
        Path returning=dijkstra(graph,target,"S");
        if (!outbound.exists()||!returning.exists())
            throw runtime_error("No permitted mission route");
        Path shortest=join(join(start,outbound),returning);

        // A distinct mission can differ on the outbound or return leg.
        // Take the less expensive of the two candidates by distance.
        Path altOut=alternativePath(graph,outbound,"S");
        Path altReturn=alternativePath(graph,returning);
        Path candidate1=join(join(start,altOut),returning);
        Path candidate2=join(join(start,outbound),altReturn);
        Path alternative=(candidate1.length<=candidate2.length)?candidate1:candidate2;
        validateRoute(graph,shortest,target);
        if (alternative.exists()) validateRoute(graph,alternative,target);
        CostModel model;

        // With constant speed/power and zero turn penalty, the shortest
        // route also minimises modelled travel time and grid energy.
        // Top-level fields preserve the practice-kit CLI output contract.
        cout<<fixed<<setprecision(6);
        cout<<"{\"destination\":\""<<target<<"\",\"route_nodes\":";
        printNodes(shortest);
        cout<<",\"path_length_m\":"<<shortest.length<<",\"shortest\":";
        printMetrics(shortest,model);
        cout<<",\"alternative\":";
        printMetrics(alternative,model);
        cout<<",\"selected_strategy\":\"minimum_distance\",\"costs_are_modelled\":true}\n";
        return 0;
    } catch (const exception& e) {
        cerr<<"Route planning error: "<<e.what()<<"\n";
        return 1;
    }
}
