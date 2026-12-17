// Frame generation (#61): block search with up to 5x5 candidates (the +-1
// and quarter-step levels): little shared memory, so many groups run at once.
#define MAX_CANDIDATES (5 * 5)
#include "fg_search.hlsli"
