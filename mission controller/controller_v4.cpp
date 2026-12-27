// ============================================================================
// HULA Autonomous Drone Mission Controller (Member 1 - v4 JSON Bridge)
//
// Compile:
//   g++ -std=c++17 controller_v4.cpp -o controller_v4.exe
//
// Run self-tests:
//   .\controller_v4.exe
//
// Run Python bridge mode (JSON lines over stdin/stdout):
//   .\controller_v4.exe --bridge
//
// Expected stdin JSON fields:
//   {"type": "...", "request_id": "...", "next_action": "...", "route_constraints": {...}}
//
// Stdout JSON format (flushed every line):
//   {"type":"state","request_id":"...","state":"...","command":"..."}
// ============================================================================

#include <iostream>
#include <string>
#include <cassert>
#include <fstream>

using namespace std;

enum class MissionState {
    START,
    SEARCH,
    ROUTE,
    BIN,
    RETURN,
    FINISH,
    FAILED
};

string stateToString(MissionState state) {
    switch (state) {
        case MissionState::START:  return "START";
        case MissionState::SEARCH: return "SEARCH";
        case MissionState::ROUTE:  return "ROUTE";
        case MissionState::BIN:    return "BIN";
        case MissionState::RETURN: return "RETURN";
        case MissionState::FINISH: return "FINISH";
        case MissionState::FAILED: return "FAILED";
    }
    return "UNKNOWN";
}

string stateToCommand(MissionState state) {
    switch (state) {
        case MissionState::START:  return "HOVER_START";
        case MissionState::SEARCH: return "SCAN_OBJECT";
        case MissionState::ROUTE:  return "PLAN_AND_FLY_ROUTE";
        case MissionState::BIN:    return "SCAN_BIN_MARKER";
        case MissionState::RETURN: return "RETURN_TO_START";
        case MissionState::FINISH: return "LAND_NOW";
        case MissionState::FAILED: return "EMERGENCY_LAND";
    }
    return "EMERGENCY_LAND";
}

struct MissionContext {
    MissionState state = MissionState::START;
    int startRetries  = 0;
    int searchRetries = 0;
    int routeRetries  = 0;
    int binRetries    = 0;
    int returnRetries = 0;
    int stepCount     = 0;
    bool hasRouteConstraints = false;

    const int MAX_RETRIES = 3;
};

// Minimal JSON field extractor (no external library required)
string extractJsonField(const string& json, const string& key) {
    string pattern = "\"" + key + "\"";
    size_t keyPos = json.find(pattern);
    if (keyPos == string::npos) return "";

    size_t colonPos = json.find(':', keyPos + pattern.size());
    if (colonPos == string::npos) return "";

    size_t pos = colonPos + 1;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) {
        pos++;
    }
    if (pos >= json.size()) return "";

    // Quoted string value
    if (json[pos] == '"') {
        size_t start = pos + 1;
        size_t end = json.find('"', start);
        if (end == string::npos) return "";
        return json.substr(start, end - start);
    }

    // Unquoted value (number or boolean)
    size_t start = pos;
    while (pos < json.size() && json[pos] != ',' && json[pos] != '}' &&
           json[pos] != ' ' && json[pos] != '\t' && json[pos] != '\r') {
        pos++;
    }
    return json.substr(start, pos - start);
}

bool hasJsonKey(const string& json, const string& key) {
    return json.find("\"" + key + "\"") != string::npos;
}

void logEvent(int step, const string& message) {
    ofstream logFile("mission_log.txt", ios::app);
    if (logFile.is_open()) {
        logFile << "[Step " << step << "] " << message << "\n";
    }
}

bool checkEmergency(MissionContext& mission, const string& msgType, const string& nextAction) {
    if (msgType == "EMERGENCY" || msgType == "emergency" ||
        msgType == "ABORT"     || msgType == "LOW_BATTERY" ||
        nextAction == "EMERGENCY" || nextAction == "ABORT" || nextAction == "LOW_BATTERY") {
        mission.state = MissionState::FAILED;
        logEvent(mission.stepCount, "OVERRIDE -> FAILED (type=" + msgType + ", action=" + nextAction + ")");
        return true;
    }
    return false;
}

void handleStart(MissionContext& mission, const string& nextAction) {
    if (nextAction == "GO_TO_A") {
        mission.state = MissionState::SEARCH;
        logEvent(mission.stepCount, "START -> SEARCH (next_action=GO_TO_A)");
    } else {
        mission.startRetries++;
        if (mission.startRetries >= mission.MAX_RETRIES) {
            mission.state = MissionState::FAILED;
            logEvent(mission.stepCount, "START -> FAILED (Max retries reached)");
        }
    }
}

void handleSearch(MissionContext& mission, const string& nextAction, bool gotConstraints) {
    if (nextAction == "PLAN_ROUTE") {
        mission.hasRouteConstraints = gotConstraints;
        mission.state = MissionState::ROUTE;
        logEvent(mission.stepCount,
                 gotConstraints
                     ? "SEARCH -> ROUTE (PLAN_ROUTE with route_constraints)"
                     : "SEARCH -> ROUTE (PLAN_ROUTE)");
    } else {
        mission.searchRetries++;
        if (mission.searchRetries >= mission.MAX_RETRIES) {
            mission.state = MissionState::FAILED;
            logEvent(mission.stepCount, "SEARCH -> FAILED (Max search retries reached)");
        }
    }
}

void handleRoute(MissionContext& mission, const string& nextAction) {
    if (nextAction == "GO_TO_BIN") {
        mission.state = MissionState::BIN;
        logEvent(mission.stepCount, "ROUTE -> BIN (next_action=GO_TO_BIN)");
    } else {
        mission.routeRetries++;
        if (mission.routeRetries >= mission.MAX_RETRIES) {
            mission.state = MissionState::FAILED;
            logEvent(mission.stepCount, "ROUTE -> FAILED (Route failure)");
        }
    }
}

void handleBin(MissionContext& mission, const string& nextAction) {
    if (nextAction == "RETURN_TO_S") {
        mission.state = MissionState::RETURN;
        logEvent(mission.stepCount, "BIN -> RETURN (Bin marker scanned, next_action=RETURN_TO_S)");
    } else {
        mission.binRetries++;
        if (mission.binRetries >= mission.MAX_RETRIES) {
            mission.state = MissionState::FAILED;
            logEvent(mission.stepCount, "BIN -> FAILED (Bin scan failure)");
        }
    }
}

void handleReturn(MissionContext& mission, const string& nextAction) {
    if (nextAction == "LAND_NOW") {
        mission.state = MissionState::FINISH;
        logEvent(mission.stepCount, "RETURN -> FINISH (next_action=LAND_NOW)");
    } else {
        mission.returnRetries++;
        if (mission.returnRetries >= mission.MAX_RETRIES) {
            mission.state = MissionState::FAILED;
            logEvent(mission.stepCount, "RETURN -> FAILED (Return failure)");
        }
    }
}

void processJsonLine(MissionContext& mission, const string& jsonLine) {
    mission.stepCount++;

    string msgType      = extractJsonField(jsonLine, "type");
    string nextAction   = extractJsonField(jsonLine, "next_action");
    bool gotConstraints = hasJsonKey(jsonLine, "route_constraints");

    if (checkEmergency(mission, msgType, nextAction)) {
        return;
    }

    switch (mission.state) {
        case MissionState::START:  handleStart(mission, nextAction); break;
        case MissionState::SEARCH: handleSearch(mission, nextAction, gotConstraints); break;
        case MissionState::ROUTE:  handleRoute(mission, nextAction); break;
        case MissionState::BIN:    handleBin(mission, nextAction); break;
        case MissionState::RETURN: handleReturn(mission, nextAction); break;
        default: break;
    }
}

void sendJsonState(const MissionContext& mission, const string& requestId) {
    cout << "{\"type\":\"state\""
         << ",\"request_id\":\"" << requestId << "\""
         << ",\"state\":\"" << stateToString(mission.state) << "\""
         << ",\"command\":\"" << stateToCommand(mission.state) << "\""
         << "}" << endl;
}

void runTests() {
    cout << "Running automated JSON bridge tests...\n";

    // Test 1: Non-matching action retries safely without crashing
    MissionContext m1;
    m1.state = MissionState::SEARCH;
    processJsonLine(m1, "{\"type\": \"OBJECT_PREDICTION\", \"request_id\": \"t1\", \"next_action\": \"RETRY\"}");
    assert(m1.state == MissionState::SEARCH);
    assert(m1.searchRetries == 1);

    // Test 2: Global emergency override works mid-flight
    MissionContext m2;
    m2.state = MissionState::ROUTE;
    processJsonLine(m2, "{\"type\": \"emergency\", \"request_id\": \"t2\", \"next_action\": \"LOW_BATTERY\"}");
    assert(m2.state == MissionState::FAILED);
    assert(stateToCommand(m2.state) == "EMERGENCY_LAND");

    // Test 3: Full mission flow (with Python json.dumps-style spacing)
    MissionContext m3;
    processJsonLine(m3, "{\"type\": \"server_event\", \"request_id\": \"1\", \"next_action\": \"GO_TO_A\"}");
    assert(m3.state == MissionState::SEARCH);

    processJsonLine(m3, "{\"type\": \"OBJECT_PREDICTION\", \"request_id\": \"2\", \"next_action\": \"PLAN_ROUTE\", \"route_constraints\": {\"zone\": \"A\"}}");
    assert(m3.state == MissionState::ROUTE);
    assert(m3.hasRouteConstraints == true);

    processJsonLine(m3, "{\"type\": \"server_event\", \"request_id\": \"3\", \"next_action\": \"GO_TO_BIN\"}");
    assert(m3.state == MissionState::BIN);
    assert(stateToCommand(m3.state) == "SCAN_BIN_MARKER");

    processJsonLine(m3, "{\"type\": \"server_event\", \"request_id\": \"4\", \"next_action\": \"RETURN_TO_S\"}");
    assert(m3.state == MissionState::RETURN);

    processJsonLine(m3, "{\"type\": \"server_event\", \"request_id\": \"5\", \"next_action\": \"LAND_NOW\"}");
    assert(m3.state == MissionState::FINISH);

    cout << "ALL JSON BRIDGE TESTS PASSED!\n";
}

void runBridgeMode() {
    MissionContext mission;
    string line;

    sendJsonState(mission, "init");

    while (mission.state != MissionState::FINISH &&
           mission.state != MissionState::FAILED &&
           getline(cin, line)) {

        if (line.empty() || line == "\r") continue;

        string requestId = extractJsonField(line, "request_id");
        processJsonLine(mission, line);
        sendJsonState(mission, requestId);
    }
}

int main(int argc, char* argv[]) {
    if (argc > 1 && string(argv[1]) == "--bridge") {
        runBridgeMode();
    } else {
        runTests();
    }
    return 0;
}