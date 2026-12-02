const int N = 16;
const int CHECK = 2, BEAT = 3;              // the two clear LEDs, column 1 end
// STRIP lists LEDs from low pitch to high pitch (bass first), which is the far
// red end of the board back toward the clear LEDs, so the pins count DOWN here.
const int STRIP[N] = {A5, A4, A3, A2,      // red     bass
                      A1, A0, 13, 12,      // yellow  low-mids
                      11, 10, 9, 8,        // green   high-mids
                      7, 6, 5, 4};         // blue    treble

char line[16];
int len = 0;
bool beatBlink = false;          // audio_speed.py planning
unsigned long lastBlink = 0;
bool blinkOn = false;

void setMask(unsigned long mask) {          // strip only
  for (int i = 0; i < N; i++) digitalWrite(STRIP[i], (mask >> i) & 1);
}

void setClear(bool check, bool beat) {
  beatBlink = false;
  digitalWrite(CHECK, check);
  digitalWrite(BEAT, beat);
}

void handle(const char *cmd) {
  if (cmd[0] == 'F') {
    unsigned long mask = strtoul(cmd + 1, NULL, 16);
    setMask(mask);
    setClear((mask >> 16) & 1, (mask >> 17) & 1);
  } else if (cmd[0] == 'L') {
    int n = constrain(atoi(cmd + 1), 0, N);
    setMask((1ul << n) - 1);
  } else if (cmd[0] == 'S') {
    switch (cmd[1]) {
      case 'R': setClear(true,  false); break;                    // listening
      case 'P': setClear(false, false); beatBlink = true; break;  // planning
      case 'D': setClear(false, true);  break;                    // drawing
      case 'Q':                                                   // no sound
      case 'E': setClear(false, false); setMask(0xF); break;      // error: red group
      case 'K': setClear(false, false); break;                    // done, keep bar
      case 'O': setClear(false, false); setMask(0); break;        // all off
    }
  }
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < N; i++) pinMode(STRIP[i], OUTPUT);
  pinMode(CHECK, OUTPUT);
  pinMode(BEAT, OUTPUT);
  // Startup : one light runs down the board in pin order, starting at
  // column 1 (check, beat, blue, green, yellow, red). 
  setClear(true, false);  delay(150);
  setClear(false, true);  delay(150);
  setClear(false, false);
  for (int i = N - 1; i >= 0; i--) { setMask(1ul << i); delay(150); }
  setMask(0);
  Serial.println("ready");   // Python waits for this before sending anything
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (len > 0) { line[len] = '\0'; handle(line); len = 0; }
    } else if (len < (int)sizeof(line) - 1) {
      line[len++] = c;
    }
  }
  if (beatBlink && millis() - lastBlink > 250) {
    lastBlink = millis();
    blinkOn = !blinkOn;
    digitalWrite(BEAT, blinkOn);
  }
}
