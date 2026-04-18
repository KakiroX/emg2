import 'package:flutter/material.dart';

void main() {
  runApp(const DrawingApp());
}

class DrawingApp extends StatelessWidget {
  const DrawingApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Coordinate Drawer',
      theme: ThemeData(primarySwatch: Colors.blue),
      home: const DrawingScreen(),
    );
  }
}

// Model to hold stroke data (either drawing or erasing)
class Stroke {
  final List<Offset> points;
  final bool isEraser;
  Stroke({required this.points, this.isEraser = false});
}

class DrawingScreen extends StatefulWidget {
  const DrawingScreen({super.key});

  @override
  State<DrawingScreen> createState() => _DrawingScreenState();
}

class _DrawingScreenState extends State<DrawingScreen> {
  List<Stroke> strokes = [];
  Stroke? currentStroke;

  // External inputs (simulated via UI below)
  double x = 150;
  double y = 150;
  bool isDrawing = false;
  bool isHovering = true;
  bool isErasing = false;

  /// Main API: This is the function you would call from your hardware/Bluetooth listener
  /// every time you receive new data from the Arduino.
  void updateInput(double newX, double newY, bool draw, bool hover, bool erase) {
    setState(() {
      x = newX;
      y = newY;
      isDrawing = draw;
      isHovering = hover;
      isErasing = erase;

      Offset newPos = Offset(x, y);

      if (isDrawing || isErasing) {
        // Erasing takes priority if both happen to be true by accident
        bool activeEraser = isErasing;
        
        // If we just started a stroke or switched tools, finalize the old one
        if (currentStroke == null || currentStroke!.isEraser != activeEraser) {
          if (currentStroke != null) {
            strokes.add(currentStroke!);
          }
          currentStroke = Stroke(points: [newPos], isEraser: activeEraser);
        } else {
          // Continue the current stroke
          currentStroke!.points.add(newPos);
        }
      } else {
        // If neither drawing nor erasing, we are just hovering (or resting). Finalize stroke.
        if (currentStroke != null) {
          strokes.add(currentStroke!);
          currentStroke = null;
        }
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Coordinate Drawer')),
      body: Column(
        children: [
          // The Canvas Area
          Expanded(
            child: Container(
              color: Colors.grey[200], // Off-white border/background area
              width: double.infinity,
              child: CustomPaint(
                painter: DrawingPainter(
                  // Pass history + current active stroke to the painter
                  strokes: List.from(strokes)..addAll(currentStroke != null ? [currentStroke!] : []),
                  cursorPos: Offset(x, y),
                  isHovering: isHovering,
                  isDrawing: isDrawing,
                  isErasing: isErasing,
                ),
              ),
            ),
          ),
          
          // Test Control Panel (Use this to test the logic before connecting hardware)
          Container(
            padding: const EdgeInsets.all(16),
            color: Colors.white,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                const Text('Simulate Input Data:', style: TextStyle(fontWeight: FontWeight.bold, fontSize: 16)),
                const SizedBox(height: 8),
                Row(
                  children: [
                    SizedBox(width: 60, child: Text('X: ${x.toStringAsFixed(1)}')),
                    Expanded(child: Slider(value: x, min: 0, max: 400, onChanged: (v) => updateInput(v, y, isDrawing, isHovering, isErasing))),
                  ],
                ),
                Row(
                  children: [
                    SizedBox(width: 60, child: Text('Y: ${y.toStringAsFixed(1)}')),
                    Expanded(child: Slider(value: y, min: 0, max: 600, onChanged: (v) => updateInput(x, v, isDrawing, isHovering, isErasing))),
                  ],
                ),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                  children: [
                    Row(children: [Switch(value: isDrawing, activeColor: Colors.blue, onChanged: (v) => updateInput(x, y, v, isHovering, isErasing)), const Text('Draw')]),
                    Row(children: [Switch(value: isHovering, activeColor: Colors.green, onChanged: (v) => updateInput(x, y, isDrawing, v, isErasing)), const Text('Hover')]),
                    Row(children: [Switch(value: isErasing, activeColor: Colors.red, onChanged: (v) => updateInput(x, y, isDrawing, isHovering, v)), const Text('Erase')]),
                  ],
                ),
                const SizedBox(height: 8),
                ElevatedButton(
                  onPressed: () => setState(() { strokes.clear(); currentStroke = null; }),
                  child: const Text('Clear Canvas')
                )
              ],
            ),
          )
        ],
      ),
    );
  }
}

class DrawingPainter extends CustomPainter {
  final List<Stroke> strokes;
  final Offset cursorPos;
  final bool isHovering;
  final bool isDrawing;
  final bool isErasing;

  DrawingPainter({
    required this.strokes,
    required this.cursorPos,
    required this.isHovering,
    required this.isDrawing,
    required this.isErasing,
  });

  @override
  void paint(Canvas canvas, Size size) {
    // 1. Draw the white canvas background
    canvas.drawRect(Rect.fromLTWH(0, 0, size.width, size.height), Paint()..color = Colors.white);

    // 2. Draw all lines (both drawn and erased)
    for (var stroke in strokes) {
      final paint = Paint()
        ..color = stroke.isEraser ? Colors.white : Colors.black
        ..strokeWidth = stroke.isEraser ? 30.0 : 4.0 // Erase uses a thick white line
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round
        ..style = PaintingStyle.stroke;

      if (stroke.points.length == 1) {
        // Draw a single dot if it's only one coordinate
        canvas.drawCircle(stroke.points.first, paint.strokeWidth / 2, paint..style = PaintingStyle.fill);
      } else if (stroke.points.length > 1) {
        // Draw continuous line for multiple coordinates
        final path = Path();
        path.moveTo(stroke.points.first.dx, stroke.points.first.dy);
        for (int i = 1; i < stroke.points.length; i++) {
          path.lineTo(stroke.points[i].dx, stroke.points[i].dy);
        }
        canvas.drawPath(path, paint);
      }
    }

    // 3. Draw the cursor indicator based on the current state
    if (isHovering || isDrawing || isErasing) {
      final cursorPaint = Paint()
        ..color = isErasing ? Colors.red : (isDrawing ? Colors.blue : Colors.green)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.0;
      
      double radius = isErasing ? 15.0 : 6.0;
      canvas.drawCircle(cursorPos, radius, cursorPaint);
      
      if (isDrawing || isErasing) {
        // Fill the circle slightly when active
        cursorPaint.style = PaintingStyle.fill;
        cursorPaint.color = cursorPaint.color.withOpacity(0.3);
        canvas.drawCircle(cursorPos, radius, cursorPaint);
      }
    }
  }

  @override
  bool shouldRepaint(covariant DrawingPainter oldDelegate) {
    return true; // Always repaint for real-time smoothness
  }
}
