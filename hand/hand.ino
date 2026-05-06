/*
 * Namn: Arduino OLED-spel med handstyrning
 * Författare: Isac Faraj
 * Datum: 2026-05-06
 * Beskrivning:
 *  - Tar emot data från Python via Serial.
 *  - Datan innehåller riktning, hastighet och handposition.
 *  - Styr en servo.
 *  - Visar ett enkelt spel på OLED-skärmen.
 *  - Spelaren styrs med handens X-position.
 */

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Servo.h>


// SKÄRMKONSTANTER


#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_RESET -1
#define SCREEN_ADDRESS 0x3C


// PINNAR


#define BUTTON_PIN 2


// OBJEKT


Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);
Servo myServo;


// SERIELL DATA OCH STYRNING


String incoming = "";
char direction = 'S';
int speedLevel = 3;
int anglePos = 90;

int handX = -1;
int handY = -1;


// TIDSVARIABLER


unsigned long lastMoveTime = 0;
unsigned long lastDisplayUpdate = 0;
unsigned long lastGameUpdate = 0;

const int CAMERA_WIDTH = 640;


// SPELVARIABLER


int playerX = 54;
const int playerY = 56;
const int playerW = 20;
const int playerH = 6;

int enemyX = 30;
int enemyY = 0;
const int enemyW = 10;
const int enemyH = 10;

bool gameOver = false;
int score = 0;

int lastButtonState = HIGH;



// HJÄLPFUNKTIONER

/*
 * Räknar ut hur snabbt servon ska uppdateras.
 */
int getDelayFromSpeed(int s) {
  return map(s, 1, 10, 35, 8);
}

/*
 * Räknar ut hur stora steg servon ska ta.
 */
int getStepSizeFromSpeed(int s) {
  return map(s, 1, 10, 1, 5);
}

/*
 * Gör om riktningstecken till text.
 */
const char* directionText(char d) {
  if (d == 'R') return "HOGER";
  if (d == 'L') return "VANSTER";
  return "STOPP";
}



// INITIERINGSFUNKTIONER


/*
 * Startar seriell kommunikation.
 */
void setupSerial() {
  Serial.begin(9600);
}

/*
 * Startar knappen.
 */
void setupButton() {
  pinMode(BUTTON_PIN, INPUT_PULLUP);
}

/*
 * Startar servon.
 */
void setupServo() {
  myServo.attach(9);
  myServo.write(anglePos);
}

/*
 * Startar OLED-skärmen.
 */
void setupOLED() {
  Wire.begin();

  if (!display.begin(SSD1306_SWITCHCAPVCC, SCREEN_ADDRESS)) {
    while (true) {
    }
  }
}

/*
 * Visar starttext på OLED-skärmen.
 */
void showStartupScreen() {
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(10, 20);
  display.println("System startar...");
  display.display();
  delay(1000);
}

/*
 * Startar slumpgeneratorn.
 */
void setupRandom() {
  randomSeed(analogRead(A0));
}


// SPELFUNKTIONER


/*
 * Återställer fienden till toppen av skärmen.
 */
void resetEnemy() {
  enemyX = random(0, SCREEN_WIDTH - enemyW);
  enemyY = 0;
}

/*
 * Återställer hela spelet.
 */
void resetGame() {
  gameOver = false;
  score = 0;
  playerX = 54;
  enemyY = 0;
  resetEnemy();
}

/*
 * Kontrollerar om spelaren träffar fienden.
 */
bool checkCollision() {
  if (playerX + playerW <= enemyX) return false;
  if (playerX >= enemyX + enemyW) return false;
  if (playerY + playerH <= enemyY) return false;
  if (playerY >= enemyY + enemyH) return false;
  return true;
}

/*
 * Uppdaterar spelet.
 */
void updateGame() {
  if (gameOver) return;

  if (millis() - lastGameUpdate >= 70) {
    lastGameUpdate = millis();

    enemyY += 3;

    if (enemyY > SCREEN_HEIGHT) {
      score++;
      resetEnemy();
    }

    if (checkCollision()) {
      gameOver = true;
    }
  }
}



// OLED-FUNKTION


/*
 * Ritar allt på OLED-skärmen.
 */
void drawOLED() {
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);

  if (!gameOver) {
    display.setTextSize(1);

    display.setCursor(0, 0);
    display.print("Score:");
    display.print(score);

    display.setCursor(70, 0);
    display.print("Srv:");
    display.print(anglePos);

    display.setCursor(0, 10);
    display.print("Dir:");
    display.print(directionText(direction));

    display.setCursor(70, 10);
    display.print("F:");
    display.print(speedLevel);

    display.fillRect(playerX, playerY, playerW, playerH, SSD1306_WHITE);
    display.fillRect(enemyX, enemyY, enemyW, enemyH, SSD1306_WHITE);
  } else {
    display.setTextSize(2);

    display.setCursor(12, 10);
    display.println("GAME");

    display.setCursor(18, 32);
    display.println("OVER");

    display.setTextSize(1);
    display.setCursor(20, 54);
    display.print("Tryck knapp");
  }

  display.display();
}


// SERIELL KOMMUNIKATION


/*
 * Läser data från Python.
 *
 * Format:
 * R,5,923,412
 *
 * R = riktning
 * 5 = hastighet
 * 923 = handX
 * 412 = handY
 */
void readSerialData() {
  if (!Serial.available()) return;

  incoming = Serial.readStringUntil('\n');
  incoming.trim();

  Serial.print("Mottaget: ");
  Serial.println(incoming);

  int firstComma = incoming.indexOf(',');
  int secondComma = incoming.indexOf(',', firstComma + 1);
  int thirdComma = incoming.indexOf(',', secondComma + 1);

  if (firstComma > 0 && secondComma > 0 && thirdComma > 0) {
    direction = incoming.charAt(0);
    speedLevel = incoming.substring(firstComma + 1, secondComma).toInt();
    handX = incoming.substring(secondComma + 1, thirdComma).toInt();
    handY = incoming.substring(thirdComma + 1).toInt();

    speedLevel = constrain(speedLevel, 1, 10);

    Serial.print("Dir=");
    Serial.print(direction);
    Serial.print(" Speed=");
    Serial.print(speedLevel);
    Serial.print(" handX=");
    Serial.print(handX);
    Serial.print(" handY=");
    Serial.println(handY);

    if (handX >= 0) {
      playerX = map(handX, 0, CAMERA_WIDTH, 0, SCREEN_WIDTH - playerW);
      playerX = constrain(playerX, 0, SCREEN_WIDTH - playerW);
    }
  } else {
    Serial.println("Fel format pa serial-data");
  }
}



// SERVOFUNKTION

/*
 * Uppdaterar servons position beroende på riktning.
 */
void updateServo() {
  int moveDelay = getDelayFromSpeed(speedLevel);
  int stepSize = getStepSizeFromSpeed(speedLevel);

  if (millis() - lastMoveTime >= (unsigned long)moveDelay) {
    lastMoveTime = millis();

    if (direction == 'R') {
      anglePos += stepSize;
    } else if (direction == 'L') {
      anglePos -= stepSize;
    }

    anglePos = constrain(anglePos, 0, 180);
    myServo.write(anglePos);
  }
}



// KNAPPFUNKTION


/*
 * Läser knapptryck.
 * Om knappen trycks ner startas spelet om.
 */
void checkButton() {
  int buttonState = digitalRead(BUTTON_PIN);

  if (lastButtonState == HIGH && buttonState == LOW) {
    resetGame();
  }

  lastButtonState = buttonState;
}



// SETUP


void setup() {
  setupSerial();
  setupButton();
  setupServo();
  setupOLED();
  setupRandom();

  showStartupScreen();

  resetGame();
}



// LOOP


void loop() {
  readSerialData();
  checkButton();
  updateServo();
  updateGame();

  if (millis() - lastDisplayUpdate >= 40) {
    lastDisplayUpdate = millis();
    drawOLED();
  }
}