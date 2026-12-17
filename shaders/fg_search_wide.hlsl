// Frame generation (#61): block search with up to 17x17 candidates plus a
// 5x5 window around the camera guess (the 1/4-size level).
#define MAX_CANDIDATES (17 * 17 + 5 * 5)
#include "fg_search.hlsli"
