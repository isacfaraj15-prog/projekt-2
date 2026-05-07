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
 * Function: getDelayFromSpeed
 * Description:
 * Räknar ut hur lång fördröjningen ska vara mellan
 * servons rörelser baserat på hastighetsnivån.
 *
 * Parameters:
 * - s -> hastighetsnivå mellan 1 och 10
 *
 * Returns:
 * - Fördröjning i millisekunder
 */
int getDelayFromSpeed(int s) {
  return map(s, 1, 10, 35, 8);
}


/*
 * Function: getStepSizeFromSpeed
 * Description:
 * Räknar ut hur stora steg servon ska ta baserat
 * på hastighetsnivån.
 *
 * Parameters:
 * - s -> hastighetsnivå mellan 1 och 10
 *
 * Returns:
 * - Stegstorlek för servons rörelse
 */
int getStepSizeFromSpeed(int s) {
  return map(s, 1, 10, 1, 5);
}


/*
 * Function: directionText
 * Description:
 * Gör om riktningstecken till text som visas på OLED-skärmen.
 *
 * Parameters:
 * - d -> riktningstecken, till exempel 'R', 'L' eller 'S'
 *
 * Returns:
 * - "HOGER"   -> om riktningen är 'R'
 * - "VANSTER" -> om riktningen är 'L'
 * - "STOPP"   -> om ingen rörelse sker
 */
const char* directionText(char d) {
  if (d == 'R') return "HOGER";
  if (d == 'L') return "VANSTER";
  return "STOPP";
}


// INITIERINGSFUNKTIONER

/*
 * Function: setupSerial
 * Description:
 * Startar seriell kommunikation mellan Arduino och datorn.
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - None
 */
void setupSerial() {
  Serial.begin(9600);
}


/*
 * Function: setupButton
 * Description:
 * Ställer in knappen som input med intern pullup-resistor.
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - None
 */
void setupButton() {
  pinMode(BUTTON_PIN, INPUT_PULLUP);
}


/*
 * Function: setupServo
 * Description:
 * Kopplar servon till pin 9 och sätter startvinkeln.
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - None
 */
void setupServo() {
  myServo.attach(9);
  myServo.write(anglePos);
}


/*
 * Function: setupOLED
 * Description:
 * Startar OLED-skärmen och stoppar programmet om
 * skärmen inte kan startas.
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - None
 */
void setupOLED() {
  Wire.begin();

  if (!display.begin(SSD1306_SWITCHCAPVCC, SCREEN_ADDRESS)) {
    while (true) {
    }
  }
}


/*
 * Function: showStartupScreen
 * Description:
 * Visar en starttext på OLED-skärmen när systemet startar.
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - None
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
 * Function: setupRandom
 * Description:
 * Startar slumpgeneratorn så att fienden får olika positioner.
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - None
 */
void setupRandom() {
  randomSeed(analogRead(A0));
}


// SPELFUNKTIONER

/*
 * Function: resetEnemy
 * Description:
 * Återställer fienden till toppen av skärmen och ger den
 * en slumpad x-position.
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - None
 */
void resetEnemy() {
  enemyX = random(0, SCREEN_WIDTH - enemyW);
  enemyY = 0;
}


/*
 * Function: resetGame
 * Description:
 * Återställer hela spelet till startläge.
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - None
 */
void resetGame() {
  gameOver = false;
  score = 0;
  playerX = 54;
  enemyY = 0;
  resetEnemy();
}


/*
 * Function: checkCollision
 * Description:
 * Kontrollerar om spelaren kolliderar med fienden.
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - true  -> spelaren träffar fienden
 * - false -> ingen kollision
 */
bool checkCollision() {
  if (playerX + playerW <= enemyX) return false;
  if (playerX >= enemyX + enemyW) return false;
  if (playerY + playerH <= enemyY) return false;
  if (playerY >= enemyY + enemyH) return false;
  return true;
}


/*
 * Function: updateGame
 * Description:
 * Uppdaterar spelet genom att flytta fienden nedåt,
 * öka poängen när fienden passerar skärmen och kontrollera
 * om spelaren kolliderar med fienden.
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - None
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
 * Function: drawOLED
 * Description:
 * Ritar spelets grafik på OLED-skärmen, till exempel poäng,
 * servovinkel, riktning, spelare och fiende. Om spelet är
 * slut visas Game Over-skärmen.
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - None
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
 * Function: readSerialData
 * Description:
 * Läser data från Python via Serial. Datan ska innehålla
 * riktning, hastighet, handens x-position och handens y-position.
 *
 * Format:
 * R,5,923,412
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - None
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
 * Function: updateServo
 * Description:
 * Uppdaterar servons position beroende på mottagen riktning
 * och hastighetsnivå.
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - None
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
 * Function: checkButton
 * Description:
 * Läser knappens tillstånd. Om knappen precis har tryckts
 * ner återställs spelet.
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - None
 */
void checkButton() {
  int buttonState = digitalRead(BUTTON_PIN);

  if (lastButtonState == HIGH && buttonState == LOW) {
    resetGame();
  }

  lastButtonState = buttonState;
}


// SETUP

/*
 * Function: setup
 * Description:
 * Körs en gång när Arduino startar. Funktionen startar
 * Serial, knapp, servo, OLED, slumpgenerator och spelet.
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - None
 */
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

/*
 * Function: loop
 * Description:
 * Körs hela tiden efter setup. Funktionen läser serial-data,
 * kontrollerar knappen, uppdaterar servo, uppdaterar spelet
 * och ritar OLED-skärmen.
 *
 * Parameters:
 * - None
 *
 * Returns:
 * - None
 */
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