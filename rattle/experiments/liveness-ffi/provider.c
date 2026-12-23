#include <stdint.h>
/* Precondition: a,b <= 127; enforced by caller. */
uint8_t rattle_add127(uint8_t a, uint8_t b) { return (uint8_t)(a + b); }
